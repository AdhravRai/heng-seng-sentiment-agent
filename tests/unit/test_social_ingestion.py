from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import requests
from heng_seng_agent.ingestion.social_normalizers import search_keywords
from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.domain.models import SourceStatus
from heng_seng_agent.ingestion.apify import (
    ActorDatasetResult,
    ApifyRESTClient,
    LIHKG_ACTOR,
    NAVER_ACTOR,
    TELEGRAM_ACTOR,
)
from heng_seng_agent.ingestion.social import ingest_social


NOW = datetime(2026, 1, 11, 12, tzinfo=timezone.utc)


class FakeRunner:
    def __init__(self, responses: list[ActorDatasetResult | Exception]) -> None:
        self.responses = deque(responses)
        self.calls: list[tuple[str, dict[str, object], float]] = []

    def run(
        self,
        actor_id: str,
        run_input: dict[str, object],
        max_total_charge_usd: float,
    ) -> ActorDatasetResult:
        self.calls.append((actor_id, run_input, max_total_charge_usd))
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response


class MutableClock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value


class FakeResponse:
    def __init__(
        self,
        payload: object,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def json(self) -> object:
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        self.responses = deque(responses)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((method, url, kwargs))
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response


def _result(run_id: str, items: list[dict[str, Any]] | None = None) -> ActorDatasetResult:
    return ActorDatasetResult(run_id=run_id, items=items or [])


def _runner(
    *,
    lihkg: list[dict[str, Any]] | None = None,
    telegram_hk: list[dict[str, Any]] | None = None,
    naver: list[dict[str, Any]] | None = None,
    telegram_kr: list[dict[str, Any]] | None = None,
    failures: dict[str, Exception] | None = None,
) -> FakeRunner:
    return FakeRunner([
        (failures or {}).get("lihkg", _result("run-lihkg", lihkg)),
        (failures or {}).get("telegram_hk", _result("run-telegram-hk", telegram_hk)),
        (failures or {}).get("naver", _result("run-naver", naver)),
        (failures or {}).get("telegram_kr", _result("run-telegram-kr", telegram_kr)),
    ])


def _ingest(
    connection,
    runner: FakeRunner,
    *,
    clock=lambda: NOW,
    max_results_per_query: int = 10,
):
    return ingest_social(
        connection,
        apify_token="test-token",
        allow_paid_runs=True,
        max_results_per_query=max_results_per_query,
        runner=runner,
        clock=clock,
    )


def test_social_jobs_cover_all_assets_and_verified_actor_inputs(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "social-jobs.sqlite3")
    runner = _runner()
    try:
        result = _ingest(connection, runner)
        assert result.status is SourceStatus.AVAILABLE
        assert [call[0] for call in runner.calls] == [
            LIHKG_ACTOR,
            TELEGRAM_ACTOR,
            NAVER_ACTOR,
            TELEGRAM_ACTOR,
        ]

        hk_keywords = runner.calls[0][1]["keywords"]
        kr_keywords = runner.calls[3][1]["keywords"]
        assert all(asset.name in hk_keywords for asset in ASSETS[:5])
        assert all(asset.name in kr_keywords for asset in ASSETS[5:])
        assert runner.calls[0][1]["dateFrom"] == "10d"
        assert runner.calls[1][1]["afterDate"] == "2026-01-01"
        assert runner.calls[2][1]["stocks"] == [
            asset.discussion_code for asset in ASSETS[5:]
        ]
        assert runner.calls[2][1]["dateFrom"] == "2026-01-01"
        assert runner.calls[2][1]["maxResults"] == 10
        assert all(call[2] == 0.25 for call in runner.calls)
    finally:
        connection.close()


def test_social_result_limits_respect_each_public_actor_schema(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "social-limits.sqlite3")
    runner = _runner()
    try:
        result = _ingest(
            connection,
            runner,
            max_results_per_query=2500,
        )
        assert result.status is SourceStatus.AVAILABLE
        assert runner.calls[0][1]["maxItems"] == 2000
        assert runner.calls[1][1]["maxResultsPerKeyword"] == 2500
        assert runner.calls[2][1]["maxResults"] == 2500
    finally:
        connection.close()


def test_naver_response_normalizes_provenance_and_persists_idempotently(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "naver-social.sqlite3")
    item = {
        "type": "post",
        "stockCode": "005930",
        "postId": "post-123",
        "url": "https://m.stock.naver.com/discussion/123?utm_source=test",
        "title": "Samsung outlook",
        "text": "Samsung demand is improving.",
        "writtenAt": "2026-01-10T15:29:55+09:00",
        "author": "investor",
        "authorProfileId": "profile-1",
        "views": 30,
        "likes": 4,
        "dislikes": 1,
        "scrapedAt": "2026-01-11T10:00:00Z",
    }
    first = _runner(naver=[item])
    first_clock = MutableClock(NOW)

    class AdvanceAfterProvider(FakeRunner):
        def run(self, actor_id, run_input, max_total_charge_usd):
            value = super().run(actor_id, run_input, max_total_charge_usd)
            if actor_id == NAVER_ACTOR:
                first_clock.value = NOW + timedelta(minutes=1)
            return value

    runner = AdvanceAfterProvider(first.responses)
    try:
        result = _ingest(connection, runner, clock=first_clock)
        row = connection.execute(
            "SELECT * FROM social_posts WHERE ticker = '005930.KS'"
        ).fetchone()
        assert result.status is SourceStatus.AVAILABLE
        assert result.records_collected == 1
        assert row["published_at_utc"] == "2026-01-10T06:29:55.000000+00:00"
        assert row["published_at_original"] == "2026-01-10T15:29:55+09:00"
        assert row["source_timezone"] == "UTC+09:00"
        assert row["author_name"] == "investor"
        assert row["likes"] == 4
        assert row["dislikes"] == 1
        assert row["collected_at_utc"] == "2026-01-11T12:01:00.000000+00:00"
        assert row["provider_run_id"] == "run-naver"
        raw = connection.execute(
            "SELECT payload_json FROM raw_payloads WHERE source = 'apify:naver'"
        ).fetchone()
        assert json.loads(raw["payload_json"])["response"] == item

        second = _ingest(connection, _runner(naver=[item]))
        assert second.status is SourceStatus.AVAILABLE
        assert connection.execute(
            "SELECT COUNT(*) FROM social_posts"
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_provider_ids_and_ticker_specific_hash_deduplicate_and_associate(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "social-dedup.sqlite3")
    naver_rows = [
        {
            "type": "post",
            "stockCode": "005930",
            "postId": "same-post-id",
            "url": f"https://m.stock.naver.com/post/1?utm_source={index}",
            "title": "Samsung",
            "text": "Samsung outlook",
            "writtenAt": "2026-01-10T10:00:00+09:00",
        }
        for index in (1, 2)
    ]
    telegram_item = {
        "id": 99,
        "source_id": "channel-1",
        "date": "2026-01-10T10:00:00Z",
        "text": "Tencent and Alibaba business outlook.",
        "matched_keywords": ["Tencent", "Alibaba"],
        "source_url": "https://t.me/finance/99",
        "source_name": "finance",
        "view_count": 90,
        "reactions": {"👍": 3, "👎": 1},
    }
    try:
        result = _ingest(
            connection,
            _runner(naver=naver_rows, telegram_hk=[telegram_item]),
        )
        naver_count = connection.execute(
            "SELECT COUNT(*) FROM social_posts WHERE ticker = '005930.KS'"
        ).fetchone()[0]
        naver_url = connection.execute(
            "SELECT original_url FROM social_posts WHERE ticker = '005930.KS'"
        ).fetchone()["original_url"]
        telegram_rows = connection.execute(
            """
            SELECT ticker, provider_payload_hash, reactions_json
            FROM social_posts WHERE source = 'telegram'
            ORDER BY ticker
            """
        ).fetchall()
        telegram_raw = connection.execute(
            "SELECT payload_hash FROM raw_payloads WHERE source = 'apify:telegram'"
        ).fetchall()
        assert result.status is SourceStatus.AVAILABLE
        assert naver_count == 1
        assert naver_url == "https://m.stock.naver.com/post/1?utm_source=2"
        assert [row["ticker"] for row in telegram_rows] == ["0700.HK", "9988.HK"]
        assert telegram_rows[0]["provider_payload_hash"] != telegram_rows[1][
            "provider_payload_hash"
        ]
        assert json.loads(telegram_rows[0]["reactions_json"]) == {"👍": 3, "👎": 1}
        assert len({row["payload_hash"] for row in telegram_raw}) == 2
    finally:
        connection.close()


def test_lihkg_response_normalizes_thread_and_discussion_metrics(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "lihkg-social.sqlite3")
    row = {
        "thread_id": "123",
        "reply_id": "reply-1",
        "title": "Tencent discussion",
        "content": "Tencent outlook",
        "own_text": "Tencent outlook",
        "author": "forum-user",
        "reply_count": 11,
        "like_count": 5,
        "dislike_count": 2,
        "created_at": "2026-01-10T20:00:00+08:00",
        "thread_url": "https://lihkg.com/thread/123/page/1",
        "source_query": "Tencent",
        "scraped_at": "2026-01-11T10:00:00Z",
    }
    reply = {
        **row,
        "reply_id": "reply-2",
        "own_text": "Tencent is a long-term holding.",
        "content": "Tencent is a long-term holding.",
    }
    try:
        result = _ingest(connection, _runner(lihkg=[row, reply]))
        stored = connection.execute(
            """
            SELECT * FROM social_posts WHERE source = 'lihkg'
            ORDER BY source_post_id
            """
        ).fetchone()
        assert result.status is SourceStatus.AVAILABLE
        assert stored["ticker"] == "0700.HK"
        assert stored["title"] == "Tencent discussion"
        assert stored["comments"] == 11
        assert stored["likes"] == 5
        assert stored["dislikes"] == 2
        assert stored["published_at_utc"] == "2026-01-10T12:00:00.000000+00:00"
        assert connection.execute(
            "SELECT COUNT(*) FROM social_posts WHERE source = 'lihkg'"
        ).fetchone()[0] == 2
    finally:
        connection.close()


def test_invalid_or_future_timestamps_are_not_persisted(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "social-invalid-time.sqlite3")
    rows = [
        {
            "type": "post",
            "stockCode": "005930",
            "postId": "naive",
            "url": "https://example.com/naive",
            "title": "Samsung",
            "text": "Samsung outlook",
            "writtenAt": "2026-01-10T10:00:00",
        },
        {
            "type": "post",
            "stockCode": "005930",
            "postId": "future",
            "url": "https://example.com/future",
            "title": "Samsung",
            "text": "Samsung outlook",
            "writtenAt": "2026-01-12T10:00:00+09:00",
        },
    ]
    try:
        result = _ingest(connection, _runner(naver=rows))
        assert result.status is SourceStatus.PARTIAL
        assert result.sources_failed == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM social_posts"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM raw_payloads WHERE source = 'apify:naver'"
        ).fetchone()[0] == 2
    finally:
        connection.close()


def test_source_failures_are_partial_and_other_actors_still_run(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "social-partial.sqlite3")
    runner = _runner(failures={"lihkg": RuntimeError("LIHKG unavailable")})
    try:
        result = _ingest(connection, runner)
        statuses = {
            row["source"]: row["status"]
            for row in connection.execute(
                "SELECT source, status FROM source_runs"
            )
        }
        assert result.status is SourceStatus.PARTIAL
        assert result.sources_succeeded == 3
        assert result.sources_failed == 1
        assert len(runner.calls) == 4
        assert statuses["apify:lihkg"] == "error"
        assert statuses["apify:naver"] == "available"
    finally:
        connection.close()


def test_missing_credentials_and_paid_run_guard_do_not_call_provider(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "social-no-credentials.sqlite3")
    runner = _runner()
    try:
        result = ingest_social(connection, apify_token=None, runner=runner, clock=lambda: NOW)
        assert result.status is SourceStatus.NOT_CONFIGURED
        assert result.sources_failed == 4
        assert not runner.calls

        disabled = ingest_social(
            connection,
            apify_token="configured",
            runner=runner,
            allow_paid_runs=False,
            clock=lambda: NOW,
        )
        assert disabled.status is SourceStatus.DISABLED
        assert disabled.sources_failed == 4
        assert not runner.calls
    finally:
        connection.close()


def test_apify_rest_retries_rate_limit_and_uses_charge_guard() -> None:
    session = FakeSession([
        FakeResponse({}, status_code=429, headers={"Retry-After": "0"}),
        FakeResponse({
            "data": {
                "id": "run-1",
                "status": "RUNNING",
                "defaultDatasetId": "dataset-1",
            }
        }, status_code=201),
        FakeResponse({
            "data": {
                "id": "run-1",
                "status": "SUCCEEDED",
                "defaultDatasetId": "dataset-1",
            }
        }),
        FakeResponse([{"id": "post"}]),
    ])
    client = ApifyRESTClient(
        "secret-token",
        session=session,  # type: ignore[arg-type]
        sleep=lambda _delay: None,
        monotonic=lambda: 1.0,
    )

    result = client.run("owner/actor", {"mode": "keyword"}, 0.75)

    assert result.run_id == "run-1"
    assert result.items == [{"id": "post"}]
    post_calls = [call for call in session.calls if call[0] == "POST"]
    assert len(post_calls) == 2
    _, url, kwargs = post_calls[-1]
    assert url.endswith("/acts/owner~actor/runs")
    assert kwargs["params"]["maxTotalChargeUsd"] == 0.75
    assert kwargs["headers"]["Authorization"] == "Bearer secret-token"
    assert kwargs["timeout"] == (10.0, 70.0)


def test_apify_dataset_is_paginated_and_permanent_errors_are_not_retried() -> None:
    first_page = [{"index": index} for index in range(1000)]
    session = FakeSession([
        FakeResponse(first_page),
        FakeResponse([{"index": 1000}]),
    ])
    client = ApifyRESTClient(
        "secret-token",
        session=session,  # type: ignore[arg-type]
        sleep=lambda _delay: None,
    )

    items = client._read_dataset("dataset")
    assert len(items) == 1001
    assert [call[2]["params"]["offset"] for call in session.calls] == [0, 1000]

    unauthorized = FakeSession([FakeResponse({}, status_code=401)])
    client = ApifyRESTClient(
        "secret-token",
        session=unauthorized,  # type: ignore[arg-type]
        sleep=lambda _delay: None,
    )
    with pytest.raises(requests.HTTPError):
        client._request("GET", "https://api.apify.com/v2/test")
    assert len(unauthorized.calls) == 1


def test_apify_read_retries_timeout_and_server_errors_but_not_run_creation() -> None:
    session = FakeSession([
        requests.Timeout("temporary timeout"),
        FakeResponse({}, status_code=503),
        FakeResponse({"ready": True}),
    ])
    delays: list[float] = []
    client = ApifyRESTClient(
        "secret-token",
        session=session,  # type: ignore[arg-type]
        sleep=delays.append,
        retry_delay=0.5,
    )

    response = client._request("GET", "https://api.apify.com/v2/test")
    assert response.json() == {"ready": True}
    assert len(session.calls) == 3
    assert delays == [0.5, 1.0]

    ambiguous_post = FakeSession([requests.Timeout("connection lost")])
    client = ApifyRESTClient(
        "secret-token",
        session=ambiguous_post,  # type: ignore[arg-type]
        sleep=lambda _delay: None,
    )
    with pytest.raises(requests.Timeout):
        client._request("POST", "https://api.apify.com/v2/actors/runs")
    assert len(ambiguous_post.calls) == 1

def test_telegram_metadata_keyword_alone_does_not_assign_ticker():
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    item = {
        "text": "Micron memory revenue increased significantly.",
        "matched_keywords": ["Tencent", "Alibaba"],
    }

    result = matching_assets("telegram", item, ASSETS[:5])

    assert result == ()


def test_telegram_matches_actual_company_mentions():
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    item = {
        "text": "Tencent and Alibaba announced a new AI investment.",
        "matched_keywords": ["Tencent", "Alibaba"],
    }

    result = matching_assets("telegram", item, ASSETS[:5])

    assert {asset.ticker for asset in result} == {
        "0700.HK",
        "9988.HK",
    }


def test_telegram_does_not_match_company_in_image_filename():
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    item = {
        "text": "A screenshot was shared: tencent.mobileqqmail.jpg",
        "matched_keywords": ["Tencent"],
    }

    assert matching_assets("telegram", item, ASSETS[:5]) == ()
def test_telegram_ignores_html_highlighted_company_in_image_filename():
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    item = {
        "text": (
            "[screenshot_2026.png] "
            "com.<mark class=\"highlight\">tencent</mark>.mqq.png"
        ),
        "matched_keywords": ["Tencent"],
    }

    assert matching_assets("telegram", item, ASSETS[:5]) == ()

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("腾讯发布新的AI投资计划", {"0700.HK"}),
        ("阿里巴巴公布新的业务计划", {"9988.HK"}),
        ("삼성전자 실적 발표", {"005930.KS"}),
        ("SK하이닉스 투자 소식", {"000660.KS"}),
        ("네이버 주가 분석", {"035420.KS"}),
        ("카카오 실적 전망", {"035720.KS"}),
        ("현대차 판매량 증가", {"005380.KS"}),
        (
            "Alibaba and SK하이닉스 discuss memory procurement",
            {"9988.HK", "000660.KS"},
        ),
    ],
)
def test_telegram_matches_localized_company_names(text, expected):
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    result = matching_assets("telegram", {"text": text}, ASSETS)

    assert {asset.ticker for asset in result} == expected


def test_telegram_does_not_confuse_samsung_electronics_with_electro_mechanics():
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    item = {"text": "삼성전기가 새로운 투자 계획을 발표했다."}

    result = matching_assets("telegram", item, ASSETS)

    assert "005930.KS" not in {asset.ticker for asset in result}


def test_telegram_does_not_match_metadata_only():
    from heng_seng_agent.ingestion.social_normalizers import matching_assets

    item = {
        "text": "Micron memory revenue increased.",
        "matched_keywords": ["Tencent", "Alibaba"],
    }

    assert matching_assets("telegram", item, ASSETS) == ()

def test_social_search_keywords_include_local_language_company_aliases() -> None:
    keywords = {
        asset.ticker: search_keywords(asset)
        for asset in ASSETS
    }

    assert "腾讯" in keywords["0700.HK"]
    assert "阿里巴巴" in keywords["9988.HK"]
    assert "삼성전자" in keywords["005930.KS"]
    assert "SK하이닉스" in keywords["000660.KS"]
    assert "현대자동차" in keywords["005380.KS"]

    assert all(
        asset.name in keywords[asset.ticker]
        for asset in ASSETS
    )
