from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable, Protocol

import requests

from heng_seng_agent.domain.models import (
    FinancialSentimentLabel,
    SentimentPrediction,
)


class SentimentClassifier(Protocol):
    @property
    def model_name(self) -> str: ...

    def classify(self, text: str) -> SentimentPrediction: ...


_POSITIVE_TERMS = (
    "beat expectations",
    "beats expectations",
    "strong growth",
    "record revenue",
    "profit increased",
    "revenue increased",
    "upgraded",
    "upgrade",
    "outperform",
    "bullish",
    "surged",
    "surge",
    "gains",
    "gain",
    "improved",
    "improvement",
    "positive",
    "growth",
    "strong",
    "profitable",
    "higher",
    "rally",
    "rebound",
    "dividend increase",
)

_NEGATIVE_TERMS = (
    "missed expectations",
    "miss expectations",
    "weak outlook",
    "profit warning",
    "revenue fell",
    "revenue declined",
    "profit fell",
    "downgraded",
    "downgrade",
    "underperform",
    "bearish",
    "crashed",
    "crash",
    "dropped",
    "drop",
    "losses",
    "loss",
    "negative",
    "declined",
    "decline",
    "weak",
    "layoffs",
    "lawsuit",
    "investigation",
    "fraud",
    "default",
    "lower",
    "sell-off",
    "plunged",
    "plunge",
    "fell",
    "falling",
)

_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|no|isn't|aren't|don't|doesn't|didn't)\b",
    re.IGNORECASE,
)


def _effective_term_counts(text: str) -> tuple[int, int]:
    counts = [0, 0]
    for polarity, terms in enumerate((_POSITIVE_TERMS, _NEGATIVE_TERMS)):
        for term in terms:
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
            for match in pattern.finditer(text):
                context = text[max(0, match.start() - 24):match.start()]
                context = re.split(r"[.!?;\n]", context)[-1]
                negated = _NEGATION_PATTERN.search(context) is not None
                if re.search(r"\bnot only\b", context):
                    negated = False
                counts[1 - polarity if negated else polarity] += 1
    return counts[0], counts[1]


class FinancialLexiconClassifier:
    """Deterministic fallback; intentionally conservative when cues conflict."""

    model_name = "financial-lexicon-v1"

    def classify(self, text: str) -> SentimentPrediction:
        normalized = text.casefold()
        positive_count, negative_count = _effective_term_counts(normalized)

        if positive_count and negative_count:
            label = FinancialSentimentLabel.NEUTRAL
            confidence = 0.55
        elif positive_count:
            label = FinancialSentimentLabel.POSITIVE
            confidence = min(0.65 + positive_count * 0.08, 0.89)
        elif negative_count:
            label = FinancialSentimentLabel.NEGATIVE
            confidence = min(0.65 + negative_count * 0.08, 0.89)
        else:
            label = FinancialSentimentLabel.NEUTRAL
            confidence = 0.5

        score = {
            FinancialSentimentLabel.POSITIVE: confidence,
            FinancialSentimentLabel.NEGATIVE: -confidence,
            FinancialSentimentLabel.NEUTRAL: 0.0,
        }[label]
        return SentimentPrediction(
            label=label,
            confidence=confidence,
            score=score,
            model_name=self.model_name,
        )


class LocalFinBERTClassifier:
    def __init__(
        self,
        predict: Callable[[str], object],
        model_name: str = "ProsusAI/finbert",
        label_map: dict[str, str] | None = None,
    ) -> None:
        self._predict = predict
        self.model_name = f"finbert:{Path(model_name).name}"
        self._label_map = {
            key.casefold(): value.casefold()
            for key, value in (label_map or {}).items()
        }

    def classify(self, text: str) -> SentimentPrediction:
        response = self._predict(text)
        if isinstance(response, list):
            if len(response) == 1 and isinstance(response[0], list):
                response = response[0]
            if not response or not all(isinstance(item, dict) for item in response):
                raise ValueError("FinBERT returned an invalid prediction shape")
            try:
                response = max(
                    response,
                    key=lambda item: float(item.get("score", float("-inf"))),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("FinBERT returned an invalid confidence") from exc
        if not isinstance(response, dict):
            raise ValueError("FinBERT returned an invalid prediction shape")

        label_value = response.get("label")
        confidence_value = response.get("score")
        if not isinstance(label_value, str):
            raise ValueError("FinBERT prediction did not contain a label")
        try:
            normalized_label = self._label_map.get(
                label_value.casefold(),
                label_value.casefold(),
            )
            label = FinancialSentimentLabel(normalized_label)
            confidence = float(confidence_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("FinBERT returned an invalid label or confidence") from exc
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("FinBERT confidence must be between zero and one")

        score = {
            FinancialSentimentLabel.POSITIVE: confidence,
            FinancialSentimentLabel.NEGATIVE: -confidence,
            FinancialSentimentLabel.NEUTRAL: 0.0,
        }[label]
        return SentimentPrediction(
            label=label,
            confidence=confidence,
            score=score,
            model_name=self.model_name,
        )


class OpenAICompatibleSentimentClassifier:
    """Financial sentiment classifier for OpenAI-compatible chat-completions APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 20.0,
        post: Callable[..., object] = requests.post,
    ) -> None:
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._post = post
        self.model_name = f"llm:{model}"

    def classify(self, text: str) -> SentimentPrediction:
        response = self._post(
            self._endpoint,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._model,
                "temperature": 0,
                "max_completion_tokens": 1024,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Classify the financial sentiment expressed in the "
                            "provided text. Return only a JSON object with "
                            'keys "label" (positive, negative, or neutral) and '
                            '"confidence" (number from 0 to 1). Judge the '
                            "text itself, not general company sentiment. If "
                            "mixed, unclear, promotional, or non-financial, "
                            "choose neutral. Do not infer facts."
                        ),
                    },
                    {"role": "user", "content": text[:6000]},
                ],
            },
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )
            if not isinstance(content, str):
                raise TypeError("message content is not text")
            # Tolerate a model wrapping its JSON in a Markdown code fence.
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
            result = json.loads(content)
            label = FinancialSentimentLabel(str(result["label"]).casefold())
            confidence = float(result["confidence"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(
                f"LLM returned an invalid sentiment response: {type(exc).__name__}: {exc}"
            ) from exc

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("LLM confidence must be between zero and one")
        score = {
            FinancialSentimentLabel.POSITIVE: confidence,
            FinancialSentimentLabel.NEGATIVE: -confidence,
            FinancialSentimentLabel.NEUTRAL: 0.0,
        }[label]
        return SentimentPrediction(
            label=label,
            confidence=confidence,
            score=score,
            model_name=self.model_name,
        )



class FallbackSentimentClassifier:
    """Switch to deterministic local sentiment after the first provider failure."""

    def __init__(
        self,
        primary: SentimentClassifier,
        fallback: SentimentClassifier,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._primary_enabled = True
        self.fallback_reason: str | None = None
        self.fallback_detail: str | None = None

    @property
    def model_name(self) -> str:
        return (
            self._primary.model_name
            if self._primary_enabled
            else self._fallback.model_name
        )

    def classify(self, text: str) -> SentimentPrediction:
        if self._primary_enabled:
            try:
                return self._primary.classify(text)
            except Exception as exc:
                self._primary_enabled = False
                self.fallback_reason = type(exc).__name__
                self.fallback_detail = str(exc)

        return self._fallback.classify(text)



@dataclass(frozen=True)
class ClassifierSelection:
    classifier: SentimentClassifier
    fallback_notice: str | None


def _load_cached_finbert(model_path: str) -> LocalFinBERTClassifier:
    transformers = import_module("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    )
    inference = transformers.pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=-1,
    )
    return LocalFinBERTClassifier(
        lambda text: inference(text, truncation=True, max_length=512),
        model_name=model_path,
        label_map={
            f"label_{index}": str(label)
            for index, label in model.config.id2label.items()
        },
    )


def select_sentiment_classifier(
    model_path: str | None = None,
    loader: Callable[[str], LocalFinBERTClassifier] = _load_cached_finbert,
    *,
    llm_api_key: str | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
) -> ClassifierSelection:
    if llm_api_key:
        if not llm_base_url or not llm_model:
            return ClassifierSelection(
                FinancialLexiconClassifier(),
                "LLM_API_KEY is set but LLM_BASE_URL or LLM_MODEL is missing; "
                "using financial-lexicon-v1.",
            )
        return ClassifierSelection(
            FallbackSentimentClassifier(
                OpenAICompatibleSentimentClassifier(
                    api_key=llm_api_key,
                    base_url=llm_base_url,
                    model=llm_model,
                ),
                FinancialLexiconClassifier(),
            ),
            None,
        )

    requested_model = model_path or "ProsusAI/finbert"
    try:
        return ClassifierSelection(loader(requested_model), None)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return ClassifierSelection(
            FinancialLexiconClassifier(),
            "FinBERT is unavailable in the local environment "
            f"({type(exc).__name__}); using financial-lexicon-v1.",
        )
