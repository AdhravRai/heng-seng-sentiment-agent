import json
from pathlib import Path

import pytest

import heng_seng_agent.cli as cli
from heng_seng_agent.domain.models import SourceStatus
from heng_seng_agent.ingestion.market import MarketIngestionResult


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


def _configure_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "cli.sqlite3"))
    monkeypatch.delenv("EXA_API_KEY", raising=False)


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

    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert news_calls == [True]
    assert result["market"]["status"] == "error"
    assert result["market"]["errors"] == ["market unavailable"]
    assert result["news"]["status"] == "available"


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

    assert cli.main(["ingest", "all"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "available"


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
    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "error"
    assert result["news"]["errors"] == ["Exa unavailable"]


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

    assert cli.main(["ingest", "all"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["market"]["status"] == "available"
    assert result["news"]["status"] == "partial"
    assert result["news"]["assets_failed"] == 1


def test_cli_rejects_non_positive_lookback() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ingest", "market", "--lookback-days", "0"])
