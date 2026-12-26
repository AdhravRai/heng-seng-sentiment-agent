from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Iterable
from uuid import UUID, uuid5, NAMESPACE_URL

from heng_seng_agent.domain.models import (
    DailySentimentAggregate,
    FinancialAnalysis,
    MarketObservation,
    NewsArticle,
    RawPayload,
    SocialPost,
    SourceRun,
)


def _parse_aware_datetime(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Timestamp must be a string")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timestamp must include timezone information")
    return parsed.astimezone(timezone.utc)


def _market_observation_needs_replacement(
    stored_close: object,
    stored_retrieved_at: object,
    official_close: object,
) -> int:
    # Invalid incoming data must never authorize replacement.
    try:
        official_close_utc = _parse_aware_datetime(official_close)
    except (TypeError, ValueError, OverflowError):
        return 0

    # Invalid stored data can be replaced by valid incoming data.
    try:
        stored_close_utc = _parse_aware_datetime(stored_close)
        stored_retrieved_at_utc = _parse_aware_datetime(stored_retrieved_at)
    except (TypeError, ValueError, OverflowError):
        return 1

    return int(
        stored_close_utc != official_close_utc
        or stored_retrieved_at_utc < stored_close_utc
    )


def _utc_isoformat(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Datetime must include timezone information")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


class IngestionRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def start_run(self, run: SourceRun) -> None:
        self.connection.execute(
            """
            INSERT INTO source_runs (
                run_id, source, ticker, status, started_at_utc, completed_at_utc,
                records_collected, error_message, provider_run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(run.run_id),
                run.source,
                run.ticker,
                run.status.value,
                run.started_at_utc.isoformat(),
                run.completed_at_utc.isoformat() if run.completed_at_utc else None,
                run.records_collected,
                run.error_message,
                run.provider_run_id,
            ),
        )

    def record_raw_payload(self, payload: RawPayload) -> bool:
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO raw_payloads (
                payload_id, source, payload_hash, payload_json, collected_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(payload.payload_id),
                payload.source,
                payload.payload_hash,
                json.dumps(payload.payload, sort_keys=True, ensure_ascii=False),
                payload.collected_at_utc.isoformat(),
            ),
        )
        return cursor.rowcount == 1

    def persist_market_observations(
        self,
        observations: Iterable[MarketObservation],
        run_id: UUID,
    ) -> int:
        self.connection.create_function(
            "market_observation_needs_replacement",
            3,
            _market_observation_needs_replacement,
        )
        inserted = 0
        for observation in observations:
            session_close_utc = _utc_isoformat(
                observation.session_close_utc
            )
            retrieved_at_utc = _utc_isoformat(
                observation.retrieved_at_utc
            )

            if (
                datetime.fromisoformat(retrieved_at_utc)
                < datetime.fromisoformat(session_close_utc)
            ):
                raise ValueError(
                    "Cannot persist an unfinished market observation"
                )

            cursor = self.connection.execute(
                """
                INSERT INTO market_observations (
                    observation_id, ticker, exchange, provider_symbol, source,
                    session_date, session_close_utc, open, high, low, close,
                    adjusted_close, volume, currency, retrieved_at_utc,
                    provider_payload_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, session_date, source) DO UPDATE SET
                    observation_id = excluded.observation_id,
                    exchange = excluded.exchange,
                    provider_symbol = excluded.provider_symbol,
                    session_close_utc = excluded.session_close_utc,
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    adjusted_close = excluded.adjusted_close,
                    volume = excluded.volume,
                    currency = excluded.currency,
                    retrieved_at_utc = excluded.retrieved_at_utc,
                    provider_payload_hash = excluded.provider_payload_hash
                WHERE
                    market_observation_needs_replacement(
                        market_observations.session_close_utc,
                        market_observations.retrieved_at_utc,
                        excluded.session_close_utc
                    ) = 1
                """,
                (
                    str(uuid5(
                        NAMESPACE_URL,
                        f"{run_id}:{observation.ticker}:{observation.session_date}:{observation.source}",
                    )),
                    observation.ticker,
                    observation.exchange.value,
                    observation.provider_symbol,
                    observation.source,
                    observation.session_date.isoformat(),
                    session_close_utc,
                    observation.open,
                    observation.high,
                    observation.low,
                    observation.close,
                    observation.adjusted_close,
                    observation.volume,
                    observation.currency,
                    retrieved_at_utc,
                    observation.provider_payload_hash,
                ),
            )
            inserted += cursor.rowcount
        return inserted

    def persist_news_articles(self, articles: Iterable[NewsArticle]) -> int:
        inserted = 0
        for article in articles:
            cursor = self.connection.execute(
                """
                INSERT INTO news_articles (
                    article_id, ticker, headline, published_at_utc, collected_at_utc,
                    source, original_url, canonical_url, article_text, summary,
                    relevance_score, provider_payload_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_url) DO NOTHING
                """,
                (
                    article.article_id,
                    article.ticker,
                    article.headline,
                    article.published_at_utc.isoformat(),
                    article.collected_at_utc.isoformat(),
                    article.source,
                    article.original_url,
                    article.canonical_url,
                    article.article_text,
                    article.summary,
                    article.relevance_score,
                    article.provider_payload_hash,
                ),
            )
            inserted += cursor.rowcount
            stored = self.connection.execute(
                "SELECT article_id FROM news_articles WHERE canonical_url = ?",
                (article.canonical_url,),
            ).fetchone()
            if stored is None:
                raise sqlite3.IntegrityError(
                    f"Could not resolve persisted news article {article.canonical_url}"
                )
            self.connection.execute(
                """
                INSERT INTO news_article_assets (article_id, ticker)
                VALUES (?, ?)
                ON CONFLICT(article_id, ticker) DO NOTHING
                """,
                (stored["article_id"], article.ticker),
            )
        return inserted

    def persist_social_posts(self, posts: Iterable[SocialPost]) -> int:
        inserted = 0
        for post in posts:
            cursor = self.connection.execute(
                """
                INSERT INTO social_posts (
                    post_id, source_post_id, ticker, asset_name, source,
                    author_identifier, author_name, title, text,
                    published_at_utc, published_at_original, source_timezone,
                    collected_at_utc, likes, comments, reposts, views,
                    follower_count, dislikes, reactions_json, original_url,
                    provider_payload_hash, provider_run_id, source_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?)
                ON CONFLICT(post_id) DO UPDATE SET
                    source_post_id = excluded.source_post_id,
                    asset_name = excluded.asset_name,
                    author_identifier = excluded.author_identifier,
                    author_name = excluded.author_name,
                    title = excluded.title,
                    text = excluded.text,
                    published_at_utc = excluded.published_at_utc,
                    published_at_original = excluded.published_at_original,
                    source_timezone = excluded.source_timezone,
                    collected_at_utc = excluded.collected_at_utc,
                    likes = excluded.likes,
                    comments = excluded.comments,
                    reposts = excluded.reposts,
                    views = excluded.views,
                    follower_count = excluded.follower_count,
                    dislikes = excluded.dislikes,
                    reactions_json = excluded.reactions_json,
                    original_url = excluded.original_url,
                    provider_payload_hash = excluded.provider_payload_hash,
                    provider_run_id = excluded.provider_run_id,
                    source_metadata_json = excluded.source_metadata_json
                """,
                (
                    post.post_id,
                    post.source_post_id,
                    post.ticker,
                    post.asset_name,
                    post.source,
                    post.author_identifier,
                    post.author_name,
                    post.title,
                    post.text,
                    _utc_isoformat(post.published_at_utc),
                    post.published_at_original,
                    post.source_timezone,
                    _utc_isoformat(post.collected_at_utc),
                    post.likes,
                    post.comments,
                    post.reposts,
                    post.views,
                    post.follower_count,
                    post.dislikes,
                    json.dumps(post.reactions, sort_keys=True, ensure_ascii=False)
                    if post.reactions is not None
                    else None,
                    post.original_url,
                    post.provider_payload_hash,
                    post.provider_run_id,
                    json.dumps(post.source_metadata, sort_keys=True, ensure_ascii=False),
                ),
            )
            inserted += cursor.rowcount
        return inserted

    def persist_financial_analyses(
        self,
        analyses: Iterable[FinancialAnalysis],
    ) -> int:
        written = 0
        for analysis in analyses:
            cursor = self.connection.execute(
                """
                INSERT INTO financial_analyses (
                    analysis_id, record_type, source_id, ticker, exchange, source,
                    published_at_utc, analyzed_at_utc, input_hash, sentiment_label,
                    sentiment_confidence, sentiment_score, direction,
                    direction_confidence, trading_stance, stance_evidence,
                    support_level, support_currency, support_evidence,
                    resistance_level, resistance_currency, resistance_evidence,
                    evidence_text, extraction_confidence, model_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(analysis_id) DO UPDATE SET
                    record_type = excluded.record_type,
                    source_id = excluded.source_id,
                    ticker = excluded.ticker,
                    exchange = excluded.exchange,
                    source = excluded.source,
                    published_at_utc = excluded.published_at_utc,
                    analyzed_at_utc = excluded.analyzed_at_utc,
                    input_hash = excluded.input_hash,
                    sentiment_label = excluded.sentiment_label,
                    sentiment_confidence = excluded.sentiment_confidence,
                    sentiment_score = excluded.sentiment_score,
                    direction = excluded.direction,
                    direction_confidence = excluded.direction_confidence,
                    trading_stance = excluded.trading_stance,
                    stance_evidence = excluded.stance_evidence,
                    support_level = excluded.support_level,
                    support_currency = excluded.support_currency,
                    support_evidence = excluded.support_evidence,
                    resistance_level = excluded.resistance_level,
                    resistance_currency = excluded.resistance_currency,
                    resistance_evidence = excluded.resistance_evidence,
                    evidence_text = excluded.evidence_text,
                    extraction_confidence = excluded.extraction_confidence,
                    model_name = excluded.model_name
                """,
                (
                    analysis.analysis_id,
                    analysis.record_type.value,
                    analysis.source_id,
                    analysis.ticker,
                    analysis.exchange.value,
                    analysis.source,
                    _utc_isoformat(analysis.published_at_utc),
                    _utc_isoformat(analysis.analyzed_at_utc),
                    analysis.input_hash,
                    analysis.sentiment_label.value,
                    analysis.sentiment_confidence,
                    analysis.sentiment_score,
                    analysis.direction.value,
                    analysis.direction_confidence,
                    analysis.trading_stance.value if analysis.trading_stance else None,
                    analysis.stance_evidence,
                    analysis.support_level,
                    analysis.support_currency,
                    analysis.support_evidence,
                    analysis.resistance_level,
                    analysis.resistance_currency,
                    analysis.resistance_evidence,
                    analysis.evidence_text,
                    analysis.extraction_confidence,
                    analysis.model_name,
                ),
            )
            written += cursor.rowcount
        return written

    def replace_daily_sentiment_aggregates(
        self,
        aggregates: Iterable[DailySentimentAggregate],
    ) -> int:
        self.connection.execute("DELETE FROM sentiment_daily_aggregates")
        values = [
            (
                aggregate.ticker,
                aggregate.exchange.value,
                aggregate.source,
                aggregate.analysis_date.isoformat(),
                aggregate.record_count,
                aggregate.sentiment_label.value,
                aggregate.average_sentiment_score,
                aggregate.average_confidence,
                aggregate.total_weight,
            )
            for aggregate in aggregates
        ]
        if values:
            self.connection.executemany(
                """
                INSERT INTO sentiment_daily_aggregates (
                    ticker, exchange, source, analysis_date, record_count,
                    sentiment_label, average_sentiment_score, average_confidence,
                    total_weight
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
        return len(values)
