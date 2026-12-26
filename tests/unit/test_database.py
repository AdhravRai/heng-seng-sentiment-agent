from pathlib import Path
import sqlite3

from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.ingestion.repository import IngestionRepository
from heng_seng_agent.domain.models import NewsArticle
from datetime import datetime, timezone
from uuid import uuid4


def test_database_initializes_schema_and_assets(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "foundation.sqlite3")
    try:
        asset_count = connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

        assert asset_count == 10
        assert {
            "assets",
            "source_runs",
            "raw_payloads",
            "social_posts",
            "news_articles",
            "financial_analyses",
            "sentiment_daily_aggregates",
        }.issubset(tables)
    finally:
        connection.close()


def test_database_enforces_foreign_keys(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "foreign-keys.sqlite3")
    try:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        connection.close()


def test_social_post_insert_remains_compatible(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "social-compatibility.sqlite3")
    try:
        connection.execute(
            """
            INSERT INTO social_posts (
                post_id, ticker, asset_name, source, text, published_at_utc,
                collected_at_utc, original_url, provider_payload_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-compatible-post",
                "0700.HK",
                "Tencent",
                "test",
                "post text",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                "https://example.com/post",
                "0123456789abcdef",
            ),
        )
        assert connection.execute(
            "SELECT post_id FROM social_posts WHERE post_id = ?",
            ("legacy-compatible-post",),
        ).fetchone()["post_id"] == "legacy-compatible-post"
    finally:
        connection.close()


def test_existing_schema_migration_preserves_posts_and_article_associations(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    legacy = sqlite3.connect(db_path)
    legacy.executescript(
        """
        CREATE TABLE assets (
            ticker TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            exchange TEXT NOT NULL,
            exchange_calendar TEXT NOT NULL,
            timezone TEXT NOT NULL,
            currency TEXT NOT NULL,
            provider_symbol TEXT NOT NULL,
            discussion_code TEXT
        );
        CREATE TABLE social_posts (
            post_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, asset_name TEXT NOT NULL,
            source TEXT NOT NULL, author_identifier TEXT, text TEXT NOT NULL,
            published_at_utc TEXT NOT NULL, collected_at_utc TEXT NOT NULL,
            likes INTEGER NOT NULL DEFAULT 0, comments INTEGER NOT NULL DEFAULT 0,
            reposts INTEGER NOT NULL DEFAULT 0, views INTEGER NOT NULL DEFAULT 0,
            follower_count INTEGER, original_url TEXT NOT NULL,
            canonical_url TEXT NOT NULL UNIQUE,
            provider_payload_hash TEXT NOT NULL
        );
        CREATE TABLE news_articles (
            article_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, headline TEXT NOT NULL,
            published_at_utc TEXT NOT NULL, collected_at_utc TEXT NOT NULL,
            source TEXT NOT NULL, original_url TEXT NOT NULL, article_text TEXT,
            summary TEXT, relevance_score REAL NOT NULL, provider_payload_hash TEXT NOT NULL
        );
        """
    )
    legacy.execute(
        """
        INSERT INTO social_posts (
            post_id, ticker, asset_name, source, text, published_at_utc,
            collected_at_utc, original_url, canonical_url, provider_payload_hash
        ) VALUES ('existing-post', '0700.HK', 'Tencent', 'test', 'text',
            '2026-01-01T00:00:00+00:00', '2026-01-02T00:00:00+00:00',
            'https://example.com/post', 'https://example.com/post', '0123456789abcdef')
        """
    )
    articles = (
        ("legacy-article-a", "0700.HK", "First", "https://example.com/news?utm_source=a", "first text"),
        ("legacy-article-b", "9988.HK", "Second", "https://example.com/news?utm_source=b", "second text"),
    )
    legacy.executemany(
        """
        INSERT INTO news_articles (
            article_id, ticker, headline, published_at_utc, collected_at_utc,
            source, original_url, article_text, summary, relevance_score,
            provider_payload_hash
        ) VALUES (?, ?, ?, '2026-01-01T00:00:00+00:00',
            '2026-01-02T00:00:00+00:00', 'test', ?, ?, NULL, 0.5, ?)
        """,
        [(*row, "0123456789abcdef") for row in articles],
    )
    legacy.commit()
    legacy.close()

    connection = initialize_database(db_path)
    try:
        assert connection.execute(
            "SELECT COUNT(*) FROM social_posts WHERE post_id = 'existing-post'"
        ).fetchone()[0] == 1
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(social_posts)")
        }
        assert "canonical_url" not in columns
        assert {
            "source_post_id",
            "author_name",
            "title",
            "published_at_original",
            "source_timezone",
            "dislikes",
            "reactions_json",
            "provider_run_id",
            "source_metadata_json",
        }.issubset(columns)
        assert connection.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0] == 1
        assert {
            row["ticker"]
            for row in connection.execute(
                """
                SELECT news_article_assets.ticker FROM news_article_assets
                JOIN news_articles USING (article_id)
                """
            )
        } == {"0700.HK", "9988.HK"}
        archived = connection.execute(
            "SELECT COUNT(*) FROM raw_payloads WHERE source = 'schema_migration'"
        ).fetchone()[0]
        assert archived == 1
        assert "first text" in connection.execute(
            "SELECT article_text FROM news_articles"
        ).fetchone()["article_text"]
        assert "second text" in connection.execute(
            "SELECT article_text FROM news_articles"
        ).fetchone()["article_text"]
    finally:
        connection.close()


def test_same_article_can_be_associated_with_multiple_tickers(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "article-associations.sqlite3")
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    repository = IngestionRepository(connection)
    try:
        for ticker in ("0700.HK", "9988.HK"):
            repository.persist_news_articles([
                NewsArticle(
                    article_id=str(uuid4()),
                    ticker=ticker,
                    headline="Shared market story",
                    published_at_utc=now,
                    collected_at_utc=now,
                    source="example.com",
                    original_url="https://example.com/shared?utm_source=test",
                    canonical_url="https://example.com/shared",
                    article_text="article text",
                    summary=None,
                    relevance_score=0.7,
                    provider_payload_hash=("a" * 64 if ticker == "0700.HK" else "b" * 64),
                )
            ])
        assert connection.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0] == 1
        assert {
            row["ticker"]
            for row in connection.execute(
                "SELECT ticker FROM news_article_assets"
            )
        } == {"0700.HK", "9988.HK"}
    finally:
        connection.close()
