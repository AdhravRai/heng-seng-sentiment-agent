from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import ValidationError

from heng_seng_agent.domain.models import (
    Asset,
    Exchange,
    NewsArticle,
    RawPayload,
    SocialPost,
    SourceRun,
    SourceStatus,
)


def test_asset_requires_exchange_consistent_metadata() -> None:
    with pytest.raises(ValidationError):
        Asset(
            ticker="0700.HK",
            name="Tencent",
            exchange=Exchange.HKEX,
            exchange_calendar="XKRX",
            timezone="Asia/Hong_Kong",
            currency="HKD",
            provider_symbol="0700.HK",
        )


def test_source_run_normalizes_utc_and_validates_times() -> None:
    started = datetime(2026, 1, 1, 9, tzinfo=timezone(timedelta(hours=8)))
    completed = datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
    run = SourceRun(
        source="lihkg",
        status=SourceStatus.AVAILABLE,
        started_at_utc=started,
        completed_at_utc=completed,
    )
    assert isinstance(run.run_id, UUID)
    assert run.started_at_utc.tzinfo == timezone.utc
    assert run.completed_at_utc == completed


def test_source_run_rejects_completion_before_start() -> None:
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    with pytest.raises(ValidationError):
        SourceRun(
            source="naver",
            status=SourceStatus.ERROR,
            started_at_utc=start,
            completed_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_social_post_rejects_naive_datetime() -> None:
    with pytest.raises(ValidationError):
        SocialPost(
            post_id="post-1",
            ticker="0700.HK",
            asset_name="Tencent",
            source="lihkg",
            text="Tencent target",
            published_at_utc=datetime(2026, 1, 1),
            collected_at_utc=datetime(2026, 1, 2, tzinfo=timezone.utc),
            original_url="https://example.com/post",
            provider_payload_hash="0123456789abcdef",
        )


def test_news_article_validates_relevance_and_utc() -> None:
    with pytest.raises(ValidationError):
        NewsArticle(
            article_id="article-1",
            ticker="005930.KS",
            headline="Samsung update",
            published_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
            collected_at_utc=datetime(2026, 1, 2, tzinfo=timezone.utc),
            source="Example News",
            original_url="https://example.com/news",
            canonical_url="https://example.com/news",
            relevance_score=1.5,
            provider_payload_hash="0123456789abcdef",
        )


def test_raw_payload_accepts_provider_independent_data() -> None:
    payload = RawPayload(
        source="test-provider",
        payload_hash="0123456789abcdef",
        payload={"sequence": 1, "nested": {"ok": True}},
        collected_at_utc=datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=1))),
    )
    assert payload.payload["nested"]["ok"] is True
    assert payload.collected_at_utc.utcoffset() == timedelta(0)
