from datetime import datetime, timezone
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.domain.models import (
    AnalysisRecordType,
    Exchange,
    FinancialAnalysis,
    FinancialSentimentLabel,
    MarketDirection,
)
from heng_seng_agent.nlp.intelligence import (
    extract_financial_intelligence,
    match_asset_mentions,
)
from heng_seng_agent.nlp.sentiment import (
    FallbackSentimentClassifier,
    FinancialLexiconClassifier,
    OpenAICompatibleSentimentClassifier,
    LocalFinBERTClassifier,
    _load_cached_finbert,
    select_sentiment_classifier,
)


def test_lexicon_classifier_returns_confident_financial_sentiment() -> None:
    prediction = FinancialLexiconClassifier().classify(
        "Tencent reported strong growth and beat expectations."
    )

    assert prediction.label == FinancialSentimentLabel.POSITIVE
    assert prediction.confidence > 0.5
    assert prediction.score == prediction.confidence


def test_lexicon_classifier_is_neutral_for_conflicting_cues() -> None:
    prediction = FinancialLexiconClassifier().classify(
        "The company reported strong growth but a weak outlook."
    )

    assert prediction.label == FinancialSentimentLabel.NEUTRAL
    assert prediction.score == 0.0


def test_lexicon_classifier_respects_negated_sentiment_cue() -> None:
    prediction = FinancialLexiconClassifier().classify(
        "The company is not bullish."
    )

    assert prediction.label == FinancialSentimentLabel.NEGATIVE


def test_lexicon_classifier_handles_missing_text_as_neutral() -> None:
    prediction = FinancialLexiconClassifier().classify("")

    assert prediction.label == FinancialSentimentLabel.NEUTRAL
    assert prediction.confidence == 0.5


def test_local_finbert_classifier_validates_sdk_style_prediction() -> None:
    classifier = LocalFinBERTClassifier(
        lambda _text: [
            {"label": "negative", "score": 0.07},
            {"label": "LABEL_0", "score": 0.93},
        ],
        label_map={"label_0": "positive"},
    )

    prediction = classifier.classify("positive outlook")

    assert prediction.label == FinancialSentimentLabel.POSITIVE
    assert prediction.confidence == 0.93
    assert prediction.model_name == "finbert:finbert"


def test_local_finbert_classifier_rejects_invalid_prediction() -> None:
    classifier = LocalFinBERTClassifier(
        lambda _text: [{"label": "LABEL_2", "score": 0.93}]
    )

    with pytest.raises(ValueError, match="invalid label"):
        classifier.classify("some text")


def test_finbert_loader_uses_only_cached_model_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool]] = []

    class FakeLoader:
        @staticmethod
        def from_pretrained(model_path: str, *, local_files_only: bool):
            calls.append((model_path, local_files_only))
            return object()

    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "positive"}))

    def fake_pipeline(_task, *, model, tokenizer, device):
        assert tokenizer is not None
        assert device == -1

        def infer(_text: str, *, truncation: bool, max_length: int):
            assert truncation is True
            assert max_length == 512
            return [{"label": "LABEL_0", "score": 0.91}]

        return infer

    fake_transformers = SimpleNamespace(
        AutoTokenizer=FakeLoader,
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda model_path, *, local_files_only: (
                calls.append((model_path, local_files_only)) or model
            )
        ),
        pipeline=fake_pipeline,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    classifier = _load_cached_finbert("cache/finbert")

    assert classifier.classify("bullish").label == FinancialSentimentLabel.POSITIVE
    assert calls == [("cache/finbert", True), ("cache/finbert", True)]


def test_unavailable_local_finbert_selects_reported_fallback() -> None:
    def unavailable(_model_path: str) -> LocalFinBERTClassifier:
        raise OSError("model is not cached")

    selection = select_sentiment_classifier(loader=unavailable)

    assert isinstance(selection.classifier, FinancialLexiconClassifier)
    assert selection.fallback_notice is not None
    assert "using financial-lexicon-v1" in selection.fallback_notice


def test_asset_matching_uses_ticker_and_company_boundaries() -> None:
    matches = match_asset_mentions(
        "Tencent 0700.HK and Samsung Electronics 005930.KS"
    )

    assert {asset.ticker for asset in matches} == {
        "0700.HK",
        "005930.KS",
    }
    assert match_asset_mentions("A 17000.HK and 0059300.KS report") == ()


def test_all_registered_asset_names_and_tickers_are_recognized() -> None:
    source = " ".join(
        f"{asset.name} {asset.ticker} {asset.discussion_code}"
        for asset in ASSETS
    )

    assert {asset.ticker for asset in match_asset_mentions(source)} == {
        asset.ticker for asset in ASSETS
    }


def test_asset_matching_ignores_ambiguous_aliases() -> None:
    shared_alias_assets = (
        ASSETS[0].model_copy(update={"discussion_code": "SHARED"}),
        ASSETS[1].model_copy(update={"discussion_code": "SHARED"}),
    )

    assert match_asset_mentions("SHARED rallied", shared_alias_assets) == ()


def test_explicit_direction_stance_and_levels_preserve_evidence() -> None:
    result = extract_financial_intelligence(
        "Bullish outlook; recommendation: buy. "
        "Support level HKD 250 and resistance at HKD 300."
    )

    assert result.direction == MarketDirection.BULLISH
    assert result.trading_stance.value == "long"
    assert result.support_level == 250.0
    assert result.support_currency == "HKD"
    assert result.resistance_level == 300.0
    assert result.resistance_currency == "HKD"
    assert result.support_evidence == "Support level HKD 250"


def test_conflicting_direction_and_stance_resolve_conservatively() -> None:
    result = extract_financial_intelligence(
        "Bullish and bearish outlook. Buy or sell the shares."
    )

    assert result.direction == MarketDirection.NEUTRAL
    assert result.trading_stance is None


def test_unsupported_or_conflicting_levels_are_not_extracted() -> None:
    result = extract_financial_intelligence(
        "The share could reach 500. Support 400, later support 350. "
        "Resistance 300-350."
    )

    assert result.support_level is None
    assert result.resistance_level is None
    assert result.support_evidence is None


def test_negated_level_is_not_extracted_and_currency_suffix_is_preserved() -> None:
    negated = extract_financial_intelligence("There is no support at 250.")
    result = extract_financial_intelligence(
        "Resistance is 300 USD; support 1,000."
    )

    assert negated.support_level is None
    assert result.support_level == 1000.0
    assert result.resistance_level == 300.0
    assert result.resistance_currency == "USD"


def test_financial_analysis_rejects_explicit_value_without_evidence() -> None:
    with pytest.raises(ValidationError, match="requires explicit source evidence"):
        FinancialAnalysis(
            analysis_id="a" * 64,
            record_type=AnalysisRecordType.SOCIAL,
            source_id="post-1",
            ticker="0700.HK",
            exchange=Exchange.HKEX,
            source="lihkg",
            published_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
            analyzed_at_utc=datetime(2026, 1, 2, tzinfo=timezone.utc),
            input_hash="b" * 64,
            sentiment_label=FinancialSentimentLabel.NEUTRAL,
            sentiment_confidence=0.5,
            sentiment_score=0.0,
            direction=MarketDirection.NEUTRAL,
            direction_confidence=0.5,
            support_level=300.0,
            evidence_text="Bullish outlook.",
            extraction_confidence=0.5,
            model_name="test",
        )


def test_financial_analysis_rejects_naive_timestamps() -> None:
    with pytest.raises(ValidationError, match="Datetime must include timezone information"):
        FinancialAnalysis(
            analysis_id="a" * 64,
            record_type=AnalysisRecordType.SOCIAL,
            source_id="post-1",
            ticker="0700.HK",
            exchange=Exchange.HKEX,
            source="lihkg",
            published_at_utc=datetime(2026, 1, 1),
            analyzed_at_utc=datetime(2026, 1, 2, tzinfo=timezone.utc),
            input_hash="b" * 64,
            sentiment_label=FinancialSentimentLabel.NEUTRAL,
            sentiment_confidence=0.5,
            sentiment_score=0.0,
            direction=MarketDirection.NEUTRAL,
            direction_confidence=0.5,
            evidence_text="Neutral report.",
            extraction_confidence=0.5,
            model_name="test",
        )


def test_openai_compatible_classifier_parses_json_response() -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {
                "choices": [
                    {"message": {"content": '{"label":"positive","confidence":0.87}'}}
                ]
            }

    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    classifier = OpenAICompatibleSentimentClassifier(
        api_key="test-secret",
        base_url="https://api.example.com/v1/",
        model="test-model",
        post=fake_post,
    )
    prediction = classifier.classify("Revenue increased.")

    assert prediction.label == FinancialSentimentLabel.POSITIVE
    assert prediction.confidence == 0.87
    assert prediction.score == 0.87
    assert prediction.model_name == "llm:test-model"
    assert calls[0][0] == "https://api.example.com/v1/chat/completions"
    assert calls[0][1]["headers"]["Authorization"] == "Bearer test-secret"


def test_openai_compatible_classifier_rejects_invalid_json_response() -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {"choices": [{"message": {"content": "not json"}}]}

    classifier = OpenAICompatibleSentimentClassifier(
        api_key="test-secret",
        base_url="https://api.example.com/v1",
        model="test-model",
        post=lambda *_args, **_kwargs: FakeResponse(),
    )

    with pytest.raises(ValueError, match="invalid sentiment response"):
        classifier.classify("Revenue increased.")


def test_fallback_classifier_disables_provider_after_first_failure() -> None:
    calls = []

    class FailingClassifier:
        model_name = "llm:test-model"

        def classify(self, _text: str):
            calls.append("remote")
            raise RuntimeError("rate limited")

    classifier = FallbackSentimentClassifier(
        FailingClassifier(),
        FinancialLexiconClassifier(),
    )
    first = classifier.classify("Revenue increased.")
    second = classifier.classify("Revenue increased.")

    assert first.model_name == "financial-lexicon-v1"
    assert second.model_name == "financial-lexicon-v1"
    assert classifier.model_name == "financial-lexicon-v1"
    assert classifier.fallback_reason == "RuntimeError"
    assert calls == ["remote"]


def test_llm_configuration_selects_openai_compatible_classifier() -> None:
    selection = select_sentiment_classifier(
        llm_api_key="test-secret",
        llm_base_url="https://api.example.com/v1",
        llm_model="test-model",
    )

    assert isinstance(selection.classifier, FallbackSentimentClassifier)
    assert selection.fallback_notice is None


def test_incomplete_llm_configuration_uses_reported_local_fallback() -> None:
    selection = select_sentiment_classifier(
        llm_api_key="test-secret",
        llm_base_url=None,
        llm_model=None,
    )

    assert isinstance(selection.classifier, FinancialLexiconClassifier)
    assert "LLM_BASE_URL or LLM_MODEL is missing" in selection.fallback_notice
