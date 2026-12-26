from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.database.schema import SCHEMA_SQL
from heng_seng_agent.domain.url_utils import canonicalize_url


def initialize_database(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")

    try:
        connection.executescript(f"BEGIN IMMEDIATE;\n{SCHEMA_SQL}")
        seed_assets(connection)
        _remove_social_canonical_url(connection)
        _migrate_social_posts(connection)
        _migrate_news_articles(connection)
        _migrate_prediction_results(connection)
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_news_articles_canonical_url "
            "ON news_articles(canonical_url)"
        )
        connection.commit()
    except Exception:
        connection.rollback()
        connection.close()
        raise
    return connection


def _migrate_prediction_results(connection: sqlite3.Connection) -> None:
    additions = {
        "prediction_evaluations": {
            "directional_coverage": (
                "REAL CHECK (directional_coverage IS NULL OR "
                "(directional_coverage >= 0.0 AND directional_coverage <= 1.0))"
            ),
            "selection_samples": (
                "INTEGER NOT NULL DEFAULT 0 CHECK (selection_samples >= 0)"
            ),
            "selection_mae": "REAL CHECK (selection_mae IS NULL OR selection_mae >= 0.0)",
            "selection_rmse": "REAL CHECK (selection_rmse IS NULL OR selection_rmse >= 0.0)",
        },
        "price_predictions": {
            "evaluation_directional_coverage": (
                "REAL CHECK (evaluation_directional_coverage IS NULL OR "
                "(evaluation_directional_coverage >= 0.0 AND "
                "evaluation_directional_coverage <= 1.0))"
            ),
        },
    }
    for table, columns_to_add in additions.items():
        existing_columns = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for column, declaration in columns_to_add.items():
            if column not in existing_columns:
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
                )


def _remove_social_canonical_url(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(social_posts)").fetchall()
    }
    if "canonical_url" not in columns:
        return

    connection.execute(
        """
        CREATE TABLE social_posts_fixed (
            post_id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            asset_name TEXT NOT NULL,
            source TEXT NOT NULL,
            author_identifier TEXT,
            text TEXT NOT NULL,
            published_at_utc TEXT NOT NULL,
            collected_at_utc TEXT NOT NULL,
            likes INTEGER NOT NULL DEFAULT 0 CHECK (likes >= 0),
            comments INTEGER NOT NULL DEFAULT 0 CHECK (comments >= 0),
            reposts INTEGER NOT NULL DEFAULT 0 CHECK (reposts >= 0),
            views INTEGER NOT NULL DEFAULT 0 CHECK (views >= 0),
            follower_count INTEGER CHECK (follower_count IS NULL OR follower_count >= 0),
            original_url TEXT NOT NULL,
            provider_payload_hash TEXT NOT NULL,
            FOREIGN KEY (ticker) REFERENCES assets(ticker)
        )
        """
    )
    connection.execute(
        """
        INSERT INTO social_posts_fixed (
            post_id, ticker, asset_name, source, author_identifier, text,
            published_at_utc, collected_at_utc, likes, comments, reposts,
            views, follower_count, original_url, provider_payload_hash
        )
        SELECT post_id, ticker, asset_name, source, author_identifier, text,
            published_at_utc, collected_at_utc, likes, comments, reposts,
            views, follower_count, original_url, provider_payload_hash
        FROM social_posts
        """
    )
    connection.execute("DROP TABLE social_posts")
    connection.execute("ALTER TABLE social_posts_fixed RENAME TO social_posts")
    connection.execute(
        """
        CREATE INDEX idx_social_posts_ticker_published
        ON social_posts(ticker, published_at_utc)
        """
    )


def _migrate_social_posts(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(social_posts)").fetchall()
    }
    additions = {
        "source_post_id": "TEXT",
        "author_name": "TEXT",
        "title": "TEXT",
        "published_at_original": "TEXT",
        "source_timezone": "TEXT",
        "dislikes": "INTEGER",
        "reactions_json": "TEXT",
        "provider_run_id": "TEXT",
        "source_metadata_json": "TEXT NOT NULL DEFAULT '{}'",
    }
    for name, declaration in additions.items():
        if name not in columns:
            connection.execute(
                f"ALTER TABLE social_posts ADD COLUMN {name} {declaration}"
            )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_social_posts_source_post
        ON social_posts(source, source_post_id)
        """
    )


def _migrate_news_articles(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(news_articles)").fetchall()
    }
    if "canonical_url" not in columns:
        connection.execute(
            "ALTER TABLE news_articles ADD COLUMN canonical_url TEXT"
        )

    connection.execute("DROP INDEX IF EXISTS idx_news_articles_canonical_url")
    rows = connection.execute(
        "SELECT * FROM news_articles ORDER BY article_id"
    ).fetchall()
    groups: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        try:
            canonical_url = canonicalize_url(row["original_url"])
        except ValueError:
            canonical_url = row["original_url"].strip()
        groups.setdefault(canonical_url, []).append(row)

    for canonical_url, group in groups.items():
        survivor = group[0]
        article_id = survivor["article_id"]
        tickers: set[str] = set()
        article_texts: list[str] = []
        summaries: list[str] = []
        for row in group:
            tickers.add(row["ticker"])
            for linked in connection.execute(
                "SELECT ticker FROM news_article_assets WHERE article_id = ?",
                (row["article_id"],),
            ):
                tickers.add(linked["ticker"])
            if row["article_text"] and row["article_text"] not in article_texts:
                article_texts.append(row["article_text"])
            if row["summary"] and row["summary"] not in summaries:
                summaries.append(row["summary"])

        connection.execute(
            """
            UPDATE news_articles
            SET canonical_url = ?, article_text = ?, summary = ?
            WHERE article_id = ?
            """,
            (
                canonical_url,
                "\n\n".join(article_texts) or None,
                "\n\n".join(summaries) or None,
                article_id,
            ),
        )
        for ticker in tickers:
            connection.execute(
                """
                INSERT OR IGNORE INTO news_article_assets (article_id, ticker)
                VALUES (?, ?)
                """,
                (article_id, ticker),
            )

        for duplicate in group[1:]:
            legacy_record = json.dumps(
                {key: duplicate[key] for key in duplicate.keys()},
                sort_keys=True,
                ensure_ascii=False,
            )
            payload_hash = hashlib.sha256(legacy_record.encode()).hexdigest()
            connection.execute(
                """
                INSERT OR IGNORE INTO raw_payloads (
                    payload_id, source, payload_hash, payload_json, collected_at_utc
                ) VALUES (?, 'schema_migration', ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    payload_hash,
                    legacy_record,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            connection.execute(
                "DELETE FROM news_article_assets WHERE article_id = ?",
                (duplicate["article_id"],),
            )
            connection.execute(
                "DELETE FROM news_articles WHERE article_id = ?",
                (duplicate["article_id"],),
            )


def seed_assets(connection: sqlite3.Connection) -> int:
    before = connection.total_changes
    connection.executemany(
        """
        INSERT INTO assets (
            ticker, name, exchange, exchange_calendar, timezone,
            currency, provider_symbol, discussion_code
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            name = excluded.name,
            exchange = excluded.exchange,
            exchange_calendar = excluded.exchange_calendar,
            timezone = excluded.timezone,
            currency = excluded.currency,
            provider_symbol = excluded.provider_symbol,
            discussion_code = excluded.discussion_code
        """,
        [
            (
                asset.ticker,
                asset.name,
                asset.exchange.value,
                asset.exchange_calendar,
                asset.timezone,
                asset.currency,
                asset.provider_symbol,
                asset.discussion_code,
            )
            for asset in ASSETS
        ],
    )
    return connection.total_changes - before
