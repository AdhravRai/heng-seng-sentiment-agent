from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Iterable
from uuid import UUID, uuid5, NAMESPACE_URL

from heng_seng_agent.domain.models import MarketObservation, NewsArticle, RawPayload, SourceRun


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
