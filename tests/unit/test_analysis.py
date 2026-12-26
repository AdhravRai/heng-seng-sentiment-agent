from datetime import datetime, timezone
from pathlib import Path

from heng_seng_agent.analysis import analyze_sentiment, engagement_weight
from heng_seng_agent.config.assets import get_asset
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.domain.models import (
    FinancialSentimentLabel,
    SentimentPrediction,
    SocialPost,
    SourceStatus,
)
from heng_seng_agent.ingestion.repository import IngestionRepository


class KeywordClassifier:
    model_name = "test-keyword-classifier"

    def classify(self, text: str) -> SentimentPrediction:
        if "strong growth" in text.casefold():
            label = FinancialSentimentLabel.POSITIVE
            confidence = 0.9
        elif "weak outlook" in text.casefold():
            label = FinancialSentimentLabel.NEGATIVE
            confidence = 0.8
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


def _post(
    post_id: str,
    text: str,
    *,
    ticker: str = "0700.HK",
    source: str = "lihkg",
    views: int = 0,
    likes: int = 0,
    comments: int = 0,
    reposts: int = 0,
    published_at: datetime | None = None,
) -> SocialPost:
    timestamp = published_at or datetime(2026, 2, 1, 10, tzinfo=timezone.utc)
    return SocialPost(
        post_id=post_id,
        ticker=ticker,
        asset_name=get_asset(ticker).name,
        source=source,
        title=None,
        text=text,
        published_at_utc=timestamp,
        collected_at_utc=timestamp,
        likes=likes,
        comments=comments,
        reposts=reposts,
        views=views,
        original_url=f"https://example.com/{post_id}",
        provider_payload_hash=(post_id.encode().hex() + "0" * 64)[:64],
    )


def _add_posts(connection, posts: list[SocialPost]) -> None:
    IngestionRepository(connection).persist_social_posts(posts)


def test_analysis_skips_missing_text_and_reports_partial_status(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "missing-text.sqlite3")
    timestamp = "2026-02-01T10:00:00+00:00"
    try:
        connection.execute(
            """
            INSERT INTO social_posts (
                post_id, ticker, asset_name, source, text, published_at_utc,
                collected_at_utc, original_url, provider_payload_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "blank-post",
                "0700.HK",
                "Tencent",
                "lihkg",
                "",
                timestamp,
                timestamp,
                "https://example.com/blank",
                "b" * 64,
            ),
        )
        result = analyze_sentiment(connection, classifier=KeywordClassifier())

        assert result.status == SourceStatus.PARTIAL
        assert result.skipped_missing_text == 1
        assert result.analysis_rows_written == 0
    finally:
        connection.close()


def test_analysis_associates_social_text_with_mentioned_asset(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "asset-association.sqlite3")
    try:
        _add_posts(
            connection,
            [_post("cross-asset", "Tencent and Samsung Electronics report strong growth.")],
        )

        analyze_sentiment(connection, classifier=KeywordClassifier())

        tickers = {
            row["ticker"]
            for row in connection.execute(
                "SELECT ticker FROM financial_analyses WHERE source_id = 'cross-asset'"
            )
        }
        assert tickers == {"0700.HK", "005930.KS"}
    finally:
        connection.close()


def test_analysis_is_idempotent_and_updates_aggregates(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "idempotency.sqlite3")
    fixed_clock = lambda: datetime(2026, 2, 2, tzinfo=timezone.utc)
    try:
        _add_posts(
            connection,
            [_post("repeat-post", "Tencent reports strong growth.")],
        )

        first = analyze_sentiment(
            connection,
            classifier=KeywordClassifier(),
            clock=fixed_clock,
        )
        second = analyze_sentiment(
            connection,
            classifier=KeywordClassifier(),
            clock=fixed_clock,
        )

        assert first.analysis_rows_written == second.analysis_rows_written == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM financial_analyses"
        ).fetchone()[0] == 1
        aggregate = connection.execute(
            """
            SELECT record_count, sentiment_label, analysis_date
            FROM sentiment_daily_aggregates
            """
        ).fetchone()
        assert tuple(aggregate) == (1, "positive", "2026-02-01")
    finally:
        connection.close()


def test_analyze_all_enriches_sentiment_only_result_in_place(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "analysis-scopes.sqlite3")
    try:
        _add_posts(
            connection,
            [_post("scope-post", "Bullish outlook; support at HKD 250.")],
        )

        sentiment_result = analyze_sentiment(
            connection,
            classifier=KeywordClassifier(),
            include_intelligence=False,
        )
        before = connection.execute(
            """
            SELECT direction, support_level, extraction_confidence
            FROM financial_analyses
            WHERE source_id = 'scope-post'
            """
        ).fetchone()
        all_result = analyze_sentiment(
            connection,
            classifier=KeywordClassifier(),
            include_intelligence=True,
        )
        after = connection.execute(
            """
            SELECT direction, support_level, extraction_confidence
            FROM financial_analyses
            WHERE source_id = 'scope-post'
            """
        ).fetchone()

        assert sentiment_result.analysis_scope == "sentiment"
        assert tuple(before) == ("neutral", None, 0.0)
        assert all_result.analysis_scope == "all"
        assert tuple(after) == ("bullish", 250.0, 0.85)
        assert connection.execute(
            "SELECT COUNT(*) FROM financial_analyses WHERE source_id = 'scope-post'"
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_news_associations_produce_one_analysis_per_ticker(tmp_path: Path) -> None:
    from heng_seng_agent.domain.models import NewsArticle

    connection = initialize_database(tmp_path / "news-tickers.sqlite3")
    timestamp = datetime(2026, 2, 1, tzinfo=timezone.utc)
    repository = IngestionRepository(connection)
    try:
        repository.persist_news_articles(
            [
                NewsArticle(
                    article_id="news-tencent",
                    ticker="0700.HK",
                    headline="Tencent and Alibaba report strong growth",
                    published_at_utc=timestamp,
                    collected_at_utc=timestamp,
                    source="example.com",
                    original_url="https://example.com/shared?utm_source=a",
                    canonical_url="https://example.com/shared",
                    article_text="Tencent and Alibaba report strong growth.",
                    relevance_score=0.9,
                    provider_payload_hash="a" * 64,
                ),
                NewsArticle(
                    article_id="news-alibaba",
                    ticker="9988.HK",
                    headline="Tencent and Alibaba report strong growth",
                    published_at_utc=timestamp,
                    collected_at_utc=timestamp,
                    source="example.com",
                    original_url="https://example.com/shared?utm_source=b",
                    canonical_url="https://example.com/shared",
                    article_text="Tencent and Alibaba report strong growth.",
                    relevance_score=0.9,
                    provider_payload_hash="b" * 64,
                ),
            ]
        )

        result = analyze_sentiment(connection, classifier=KeywordClassifier())

        assert result.analysis_rows_written == 2
        assert {
            row["ticker"]
            for row in connection.execute(
                "SELECT ticker FROM financial_analyses WHERE record_type = 'news'"
            )
        } == {"0700.HK", "9988.HK"}
    finally:
        connection.close()


def test_engagement_weight_has_baseline_and_viral_cap() -> None:
    assert engagement_weight(None, None, None, None) == 1.0
    assert engagement_weight(10**9, 10**9, 10**9, 10**9) == 2.0


def test_aggregates_are_partitioned_by_ticker_exchange_source_and_utc_date(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "aggregate-dimensions.sqlite3")
    try:
        _add_posts(
            connection,
            [
                _post("lihkg-day-one", "strong growth", source="lihkg"),
                _post("naver-day-one", "weak outlook", source="naver"),
                _post(
                    "lihkg-day-two",
                    "neutral mention",
                    ticker="9988.HK",
                    source="lihkg",
                    published_at=datetime(2026, 2, 2, 10, tzinfo=timezone.utc),
                ),
            ],
        )

        analyze_sentiment(connection, classifier=KeywordClassifier())

        groups = {
            (
                row["ticker"],
                row["exchange"],
                row["source"],
                row["analysis_date"],
                row["record_count"],
            )
            for row in connection.execute(
                "SELECT ticker, exchange, source, analysis_date, record_count "
                "FROM sentiment_daily_aggregates"
            )
        }
        assert groups == {
            ("0700.HK", "HKEX", "lihkg", "2026-02-01", 1),
            ("0700.HK", "HKEX", "naver", "2026-02-01", 1),
            ("9988.HK", "HKEX", "lihkg", "2026-02-02", 1),
        }
    finally:
        connection.close()


def test_viral_post_cannot_dominate_weighted_aggregate(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "engagement-cap.sqlite3")
    posts = [
        _post("viral-positive", "Tencent reports strong growth.", views=10**9),
        *[
            _post(f"regular-negative-{index}", "Tencent warns of a weak outlook.")
            for index in range(10)
        ],
    ]
    try:
        _add_posts(connection, posts)

        analyze_sentiment(connection, classifier=KeywordClassifier())

        aggregate = connection.execute(
            """
            SELECT record_count, average_sentiment_score, sentiment_label,
                total_weight
            FROM sentiment_daily_aggregates
            WHERE ticker = '0700.HK'
            """
        ).fetchone()
        assert aggregate["record_count"] == 11
        assert aggregate["average_sentiment_score"] < 0.0
        assert aggregate["sentiment_label"] == "negative"
        assert aggregate["total_weight"] <= 12.0
    finally:
        connection.close()


def test_invalid_publication_timestamp_is_reported_not_persisted(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "invalid-published.sqlite3")
    timestamp = "2026-02-01T10:00:00+00:00"
    try:
        connection.execute(
            """
            INSERT INTO social_posts (
                post_id, ticker, asset_name, source, text, published_at_utc,
                collected_at_utc, original_url, provider_payload_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "bad-time",
                "0700.HK",
                "Tencent",
                "lihkg",
                "Tencent reports strong growth",
                "2026-02-01T10:00:00",
                timestamp,
                "https://example.com/bad-time",
                "c" * 64,
            ),
        )
        result = analyze_sentiment(connection, classifier=KeywordClassifier())

        assert result.status == SourceStatus.PARTIAL
        assert result.errors
        assert connection.execute(
            "SELECT COUNT(*) FROM financial_analyses"
        ).fetchone()[0] == 0
    finally:
        connection.close()
