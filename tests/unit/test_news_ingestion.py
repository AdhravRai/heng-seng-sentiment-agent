from datetime import date, datetime, timezone
import json
from types import SimpleNamespace

import pytest
import requests

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.ingestion.news import (
    ExaNewsProvider,
    canonicalize_url,
    ingest_news,
    normalize_news_results,
    parse_exa_datetime,
)


def test_news_response_parsing_and_timestamp_normalization() -> None:
    asset = SimpleNamespace(ticker="0700.HK", name="Tencent", provider_symbol="0700.HK")
    response = SimpleNamespace(results=[
        SimpleNamespace(
            title="Tencent reports earnings",
            url="https://news.example.com/article?id=1&utm_source=rss#top",
            published_date="2026-01-05T08:30:00+08:00",
            text="Tencent earnings article",
            summary="Earnings summary",
            score=0.8,
            author="Example News",
        )
    ])
    articles = normalize_news_results(
        asset,
        response,
        datetime(2026, 1, 5, tzinfo=timezone.utc),
    )
    assert len(articles) == 1
    assert articles[0].ticker == "0700.HK"
    assert articles[0].published_at_utc.isoformat() == "2026-01-05T00:30:00+00:00"
    assert articles[0].canonical_url == "https://news.example.com/article?id=1"


def test_url_canonicalization_and_deduplication() -> None:
    first = canonicalize_url("HTTP://News.Example.COM/story?id=1&utm_source=rss#section")
    second = canonicalize_url("https://news.example.com/story?id=1")
    assert first == "https://news.example.com/story?id=1"
    assert first == second
    assert canonicalize_url("http://news.example.com:8080/story") == (
        "https://news.example.com:8080/story"
    )


def test_invalid_news_timestamp_is_skipped() -> None:
    asset = SimpleNamespace(ticker="0700.HK")
    response = SimpleNamespace(results=[
        SimpleNamespace(
            title="Invalid",
            url="https://example.com/invalid",
            published_date="not-a-date",
            score=0.5,
        )
    ])
    assert normalize_news_results(
        asset,
        response,
        datetime(2026, 1, 5, tzinfo=timezone.utc),
    ) == []


def test_naive_news_timestamp_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        parse_exa_datetime("2026-01-05T08:30:00")


def test_missing_credentials_are_graceful(tmp_path) -> None:
    connection = initialize_database(tmp_path / "news.sqlite3")
    try:
        result = ingest_news(connection, api_key=None)
        assert result["status"] == "not_configured"
        assert result["records_collected"] == 0
        assert connection.execute(
            "SELECT status FROM source_runs WHERE source = 'exa'"
        ).fetchone()["status"] == "not_configured"
    finally:
        connection.close()


def test_news_database_persistence_and_deduplication(tmp_path) -> None:
    connection = initialize_database(tmp_path / "news.sqlite3")
    response_times: list[datetime] = []

    def search(_query: str, _ticker: str, _params: dict) -> SimpleNamespace:
        response_times.append(datetime.now(timezone.utc))
        return SimpleNamespace(results=[
            SimpleNamespace(
                title="Tencent news",
                url="https://example.com/news",
                published_date="2026-01-05T08:30:00+08:00",
                text="News text",
                summary="News summary",
                score=0.9,
            )
        ])

    provider = ExaNewsProvider(
        api_key="test-key",
        retries=2,
        retry_delay_seconds=0,
        search_factory=search,
    )
    try:
        first = ingest_news(
            connection,
            lookback_days=30,
            end_date=date(2026, 1, 6),
            provider=provider,
        )
        count = connection.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0]
        association_count = connection.execute(
            "SELECT COUNT(*) FROM news_article_assets"
        ).fetchone()[0]
        raw_payloads = [
            json.loads(row["payload_json"])
            for row in connection.execute(
                "SELECT payload_json FROM raw_payloads WHERE source = 'exa'"
            )
        ]
        published_and_collected = connection.execute(
            "SELECT published_at_utc, collected_at_utc FROM news_articles"
        ).fetchone()
        second = ingest_news(
            connection,
            lookback_days=30,
            end_date=date(2026, 1, 6),
            provider=provider,
        )
        count_after = connection.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0]
        assert first["assets_succeeded"] == 10
        assert count == 1
        assert association_count == 10
        assert len(raw_payloads) == 10
        assert {payload["ticker"] for payload in raw_payloads} == {
            asset.ticker for asset in ASSETS
        }
        assert all("results" in payload["response"] for payload in raw_payloads)
        assert datetime.fromisoformat(
            published_and_collected["published_at_utc"]
        ) < datetime.fromisoformat(published_and_collected["collected_at_utc"])
        assert datetime.fromisoformat(
            published_and_collected["collected_at_utc"]
        ) >= response_times[0]
        assert second["records_inserted"] == 0
        assert count_after == count
    finally:
        connection.close()


def test_exa_retry_then_success() -> None:
    calls = 0

    def flaky(_query: str, _ticker: str, _params: dict) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError("request timeout")
        return SimpleNamespace(results=[])

    provider = ExaNewsProvider(
        api_key="test-key",
        retries=3,
        retry_delay_seconds=0,
        search_factory=flaky,
    )
    result = provider.search(
        SimpleNamespace(ticker="0700.HK", name="Tencent", provider_symbol="0700.HK"),
        date(2026, 1, 1),
        date(2026, 1, 6),
    )
    assert isinstance(result, SimpleNamespace)
    assert calls == 3


@pytest.mark.parametrize("status_code", [429, 500, 503, 599])
def test_actual_sdk_http_error_shape_is_retried(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    class Response:
        def __init__(self, status: int) -> None:
            self.status_code = status
            self.text = "transient"

        def json(self):
            return {"results": []}

    statuses = [status_code, 200]
    calls: list[dict[str, object]] = []

    def request(*args, **kwargs):
        calls.append(kwargs)
        return Response(statuses.pop(0))

    monkeypatch.setattr("heng_seng_agent.ingestion.news.requests.request", request)
    provider = ExaNewsProvider(
        api_key="test-key",
        retries=2,
        retry_delay_seconds=0,
        timeout_seconds=0.75,
    )
    result = provider.search(
        ASSETS[0],
        date(2026, 1, 1),
        date(2026, 1, 5),
    )
    assert result.results == []
    assert len(calls) == 2
    assert all(call["timeout"] == 0.75 for call in calls)


def test_permanent_sdk_http_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response:
        status_code = 401
        text = "unauthorized"

    calls = 0

    def request(*args, **kwargs):
        nonlocal calls
        calls += 1
        return Response()

    monkeypatch.setattr("heng_seng_agent.ingestion.news.requests.request", request)
    provider = ExaNewsProvider(
        api_key="bad-key",
        retries=3,
        retry_delay_seconds=0,
    )
    with pytest.raises(RuntimeError, match="status code 401"):
        provider.search(ASSETS[0], date(2026, 1, 1), date(2026, 1, 5))
    assert calls == 1


@pytest.mark.parametrize(
    "exception",
    [requests.exceptions.ConnectionError("connection reset"),
     requests.exceptions.Timeout("request timed out")],
)
def test_connection_and_timeout_errors_are_retried(
    monkeypatch: pytest.MonkeyPatch,
    exception: Exception,
) -> None:
    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {"results": []}

    calls = 0

    def request(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise exception
        return Response()

    monkeypatch.setattr("heng_seng_agent.ingestion.news.requests.request", request)
    provider = ExaNewsProvider(
        api_key="test-key",
        retries=2,
        retry_delay_seconds=0,
    )
    result = provider.search(
        ASSETS[0],
        date(2026, 1, 1),
        date(2026, 1, 5),
    )
    assert result.results == []
    assert calls == 2


@pytest.mark.parametrize("status_code", [400, 401])
def test_invalid_request_and_auth_errors_are_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    class Response:
        def __init__(self) -> None:
            self.status_code = status_code
            self.text = "permanent error"

    calls = 0

    def request(*args, **kwargs):
        nonlocal calls
        calls += 1
        return Response()

    monkeypatch.setattr("heng_seng_agent.ingestion.news.requests.request", request)
    provider = ExaNewsProvider(
        api_key="test-key",
        retries=3,
        retry_delay_seconds=0,
    )
    with pytest.raises(RuntimeError, match=f"status code {status_code}"):
        provider.search(ASSETS[0], date(2026, 1, 1), date(2026, 1, 5))
    assert calls == 1
