import json
from pathlib import Path

import pytest

import heng_seng_agent.cli as cli
from heng_seng_agent.analysis import AnalysisRunResult
from heng_seng_agent.domain.models import SourceStatus
from heng_seng_agent.ingestion.market import MarketIngestionResult
from heng_seng_agent.ingestion.social import SocialIngestionResult
from heng_seng_agent.config.settings import Settings

def _market_result(
    status: SourceStatus = SourceStatus.AVAILABLE,
    failures: int = 0,
) -> MarketIngestionResult:
    return MarketIngestionResult(
        status=status,
        records_collected=5,
        records_inserted=5,
        assets_attempted=10,
        assets_succeeded=10 - failures,
        assets_failed=failures,
        errors=("provider failed",) if failures else (),
    )


def _news_result(status: str = "available", failures: int = 0) -> dict[str, object]:
    return {
        "status": status,
        "assets_attempted": 10,
        "assets_succeeded": 10 - failures,
        "assets_failed": failures,
        "records_collected": 5,
        "records_inserted": 5,
        "errors": ["provider failed"] if failures else [],
    }


def _social_result(
    status: SourceStatus = SourceStatus.AVAILABLE,
    failures: int = 0,
) -> SocialIngestionResult:
    return SocialIngestionResult(
        status=status,
        sources_attempted=4,
        sources_succeeded=4 - failures,
        sources_failed=failures,
        records_collected=5,
        records_inserted=5,
        errors=("provider failed",) if failures else (),
    )


def _configure_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "cli.sqlite3"))
    monkeypatch.setenv("EXA_API_KEY", " ")
    monkeypatch.delenv("FINBERT_MODEL_PATH", raising=False)
    monkeypatch.setenv("LLM_API_KEY", " ")
    monkeypatch.setenv("LLM_BASE_URL", " ")
    monkeypatch.setenv("LLM_MODEL", " ")
    monkeypatch.setattr(
        cli,
        "Settings",
        lambda: Settings(_env_file=None),
    )

def test_cli_market_success_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    calls: list[int] = []
    monkeypatch.setattr(
        cli,
        "ingest_market",
        lambda _connection, lookback_days: calls.append(lookback_days) or _market_result(),
    )

    assert cli.main(["ingest", "market", "--lookback-days", "30"]) == 0
    assert calls == [30]
    assert json.loads(capsys.readouterr().out)["status"] == "available"


def test_cli_market_partial_failure_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_market",
        lambda *_args, **_kwargs: _market_result(SourceStatus.PARTIAL, failures=1),
    )

    assert cli.main(["ingest", "market"]) == 1
    assert json.loads(capsys.readouterr().out)["errors"] == ["provider failed"]


def test_cli_news_success_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    calls: list[tuple[int, str | None]] = []
    monkeypatch.setattr(
        cli,
        "ingest_news",
        lambda _connection, lookback_days, api_key: (
            calls.append((lookback_days, api_key)) or _news_result()
        ),
    )

    assert cli.main(["ingest", "news", "--lookback-days", "14"]) == 0
    assert calls == [(14, None)]
    assert json.loads(capsys.readouterr().out)["status"] == "available"


def test_cli_news_partial_failure_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_news",
        lambda *_args, **_kwargs: _news_result("partial", failures=1),
    )

    assert cli.main(["ingest", "news"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "partial"
    assert result["assets_failed"] == 1


def test_cli_news_not_configured_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)

    assert cli.main(["ingest", "news"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "not_configured"


def test_cli_all_runs_news_after_market_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    news_calls: list[bool] = []

    def fail_market(*_args, **_kwargs):
        raise RuntimeError("market unavailable")

    monkeypatch.setattr(cli, "ingest_market", fail_market)
    monkeypatch.setattr(
        cli,
        "ingest_news",
        lambda *_args, **_kwargs: news_calls.append(True) or _news_result(),
    )
    monkeypatch.setattr(cli, "ingest_social", lambda *_args, **_kwargs: _social_result())

    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert news_calls == [True]
    assert result["market"]["status"] == "error"
    assert result["market"]["errors"] == ["market unavailable"]
    assert result["news"]["status"] == "available"
    assert result["social"]["status"] == "available"


def test_cli_analyze_sentiment_and_all_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    calls: list[tuple[str | None, bool]] = []

    def fake_analysis(_connection, *, model_path, include_intelligence, **_kwargs):
        calls.append((model_path, include_intelligence))
        return AnalysisRunResult(
            status=SourceStatus.AVAILABLE,
            analysis_scope="all" if include_intelligence else "sentiment",
            model_name="financial-lexicon-v1",
            source_records_seen=2,
            analysis_rows_written=2,
            skipped_missing_text=0,
            aggregates_written=2,
            fallback_notice="FinBERT unavailable; using fallback.",
            errors=(),
        )

    monkeypatch.setattr(cli, "analyze_sentiment", fake_analysis)

    assert cli.main([
        "analyze",
        "sentiment",
        "--model-path",
        "local/finbert",
    ]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["analysis_scope"] == "sentiment"
    assert first["model_name"] == "financial-lexicon-v1"
    assert first["fallback_notice"]
    assert cli.main(["analyze", "all"]) == 0
    assert calls == [("local/finbert", False), (None, True)]


def test_cli_analysis_partial_status_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "analyze_sentiment",
        lambda *_args, **_kwargs: AnalysisRunResult(
            status=SourceStatus.PARTIAL,
            analysis_scope="sentiment",
            model_name="financial-lexicon-v1",
            source_records_seen=1,
            analysis_rows_written=1,
            skipped_missing_text=0,
            aggregates_written=1,
            fallback_notice=None,
            errors=("news:bad-time: invalid timestamp",),
        ),
    )

    assert cli.main(["analyze", "sentiment"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "partial"


def test_cli_all_reports_both_successful_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_market",
        lambda *_args, **_kwargs: _market_result(),
    )
    monkeypatch.setattr(
        cli,
        "ingest_news",
        lambda *_args, **_kwargs: _news_result(),
    )
    monkeypatch.setattr(cli, "ingest_social", lambda *_args, **_kwargs: _social_result())

    assert cli.main(["ingest", "all"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "available"
    assert result["social"]["status"] == "available"


def test_cli_all_preserves_market_result_when_news_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_market",
        lambda *_args, **_kwargs: _market_result(),
    )

    def fail_news(*_args, **_kwargs):
        raise RuntimeError("Exa unavailable")

    monkeypatch.setattr(cli, "ingest_news", fail_news)
    monkeypatch.setattr(cli, "ingest_social", lambda *_args, **_kwargs: _social_result())
    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "error"
    assert result["news"]["errors"] == ["Exa unavailable"]
    assert result["social"]["status"] == "available"


def test_cli_all_partial_news_failure_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_market",
        lambda *_args, **_kwargs: _market_result(),
    )
    monkeypatch.setattr(
        cli,
        "ingest_news",
        lambda *_args, **_kwargs: _news_result("partial", failures=1),
    )
    monkeypatch.setattr(cli, "ingest_social", lambda *_args, **_kwargs: _social_result())

    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "partial"
    assert result["news"]["assets_failed"] == 1
    assert result["social"]["status"] == "available"


def test_cli_social_success_passes_configuration_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setenv("APIFY_API_TOKEN", "unit-test-token")
    calls: list[dict[str, object]] = []

    def fake_social(_connection, **kwargs):
        calls.append(kwargs)
        return _social_result()

    monkeypatch.setattr(cli, "ingest_social", fake_social)
    assert cli.main([
        "ingest",
        "social",
        "--social-lookback-days",
        "7",
        "--max-results-per-query",
        "20",
        "--max-total-charge-usd",
        "0.5",
        "--allow-paid-runs",
    ]) == 0
    assert calls[0]["lookback_days"] == 7
    assert calls[0]["max_results_per_query"] == 20
    assert calls[0]["max_total_charge_usd"] == 0.5
    assert calls[0]["allow_paid_runs"] is True
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "available"
    assert result["sources_attempted"] == 4


def test_cli_social_missing_credentials_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setenv("APIFY_API_TOKEN", "")

    assert cli.main(["ingest", "social"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "not_configured"
    assert result["sources_failed"] == 4


def test_cli_social_partial_failure_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_social",
        lambda *_args, **_kwargs: _social_result(SourceStatus.PARTIAL, failures=1),
    )

    assert cli.main(["ingest", "social"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "partial"
    assert result["sources_failed"] == 1


def test_cli_all_reports_social_failure_without_losing_other_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "ingest_market",
        lambda *_args, **_kwargs: _market_result(),
    )
    monkeypatch.setattr(
        cli,
        "ingest_news",
        lambda *_args, **_kwargs: _news_result(),
    )

    def fail_social(*_args, **_kwargs):
        raise RuntimeError("Apify unavailable")

    monkeypatch.setattr(cli, "ingest_social", fail_social)
    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "available"
    assert result["social"]["status"] == "error"
    assert result["social"]["sources_attempted"] == 0
    assert result["social"]["errors"] == ["Apify unavailable"]


def test_cli_rejects_non_positive_lookback() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ingest", "market", "--lookback-days", "0"])



def test_cli_analysis_passes_llm_configuration_to_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_database(monkeypatch, tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "unit-test-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    received: dict[str, object] = {}

    def fake_analysis(_connection, **kwargs):
        received.update(kwargs)
        return AnalysisRunResult(
            status=SourceStatus.AVAILABLE,
            analysis_scope="all",
            model_name="llm:openai/gpt-oss-20b",
            source_records_seen=1,
            analysis_rows_written=1,
            skipped_missing_text=0,
            aggregates_written=1,
            fallback_notice=None,
            errors=(),
        )

    monkeypatch.setattr(cli, "analyze_sentiment", fake_analysis)

    assert cli.main(["analyze", "all"]) == 0
    assert received["llm_api_key"] == "unit-test-secret"
    assert received["llm_base_url"] == "https://api.groq.com/openai/v1"
    assert received["llm_model"] == "openai/gpt-oss-20b"
    assert json.loads(capsys.readouterr().out)["model_name"] == (
        "llm:openai/gpt-oss-20b"
    )
