from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from heng_seng_agent.config.assets import get_asset
from heng_seng_agent.dashboard.metrics import (
    build_asset_metrics,
    dashboard_rankings,
    engagement_comparison,
)
from heng_seng_agent.dashboard.queries import (
    DashboardFilters,
    get_date_bounds,
    get_source_options,
    load_dashboard_snapshot,
    open_readonly_connection,
)
from heng_seng_agent.database.connection import initialize_database


def _insert_post(
    connection: sqlite3.Connection,
    post_id: str,
    ticker: str,
    source: str,
    published_at: str,
) -> None:
    connection.execute(
        """
        INSERT INTO social_posts (
            post_id, ticker, asset_name, source, text, published_at_utc,
            collected_at_utc, original_url, provider_payload_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            post_id,
            ticker,
            get_asset(ticker).name,
            source,
            "Stored source text",
            published_at,
            "2026-02-05T12:00:00+00:00",
            f"https://example.com/{post_id}",
            (post_id.encode().hex() + "0" * 64)[:64],
        ),
    )


def _insert_analysis(
    connection: sqlite3.Connection,
    source_id: str,
    ticker: str,
    record_type: str,
    source: str,
    published_at: str,
    *,
    sentiment_score: float = 0.6,
    sentiment_label: str = "positive",
    direction: str = "bullish",
    stance: str | None = None,
    stance_evidence: str | None = None,
    support_level: float | None = None,
    support_evidence: str | None = None,
) -> None:
    asset = get_asset(ticker)
    connection.execute(
        """
        INSERT INTO financial_analyses (
            analysis_id, record_type, source_id, ticker, exchange, source,
            published_at_utc, analyzed_at_utc, input_hash, sentiment_label,
            sentiment_confidence, sentiment_score, direction,
            direction_confidence, trading_stance, stance_evidence,
            support_level, support_currency, support_evidence,
            resistance_level, resistance_currency, resistance_evidence,
            evidence_text, extraction_confidence, model_name
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?
        )
        """,
        (
            (source_id.encode().hex() + "a" * 64)[:64],
            record_type,
            source_id,
            ticker,
            asset.exchange.value,
            source,
            published_at,
            "2026-02-05T12:00:00+00:00",
            "b" * 64,
            sentiment_label,
            0.9,
            sentiment_score,
            direction,
            0.8,
            stance,
            stance_evidence,
            support_level,
            asset.currency if support_level is not None else None,
            support_evidence,
            None,
            None,
            None,
            "Persisted source evidence",
            0.85 if direction != "neutral" else 0.0,
            "test-model",
        ),
    )


def _insert_market(
    connection: sqlite3.Connection,
    ticker: str,
    session_date: str,
    close: float,
) -> None:
    asset = get_asset(ticker)
    connection.execute(
        """
        INSERT INTO market_observations (
            observation_id, ticker, exchange, provider_symbol, source,
            session_date, session_close_utc, open, high, low, close,
            adjusted_close, volume, currency, retrieved_at_utc,
            provider_payload_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            f"market-{ticker}-{session_date}",
            ticker,
            asset.exchange.value,
            asset.provider_symbol,
            "yfinance",
            session_date,
            f"{session_date}T08:00:00+00:00",
            close,
            close + 1,
            close - 1,
            close,
            close,
            1000,
            asset.currency,
            f"{session_date}T09:00:00+00:00",
            "c" * 64,
        ),
    )


def _insert_news(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        INSERT INTO news_articles (
            article_id, ticker, headline, published_at_utc, collected_at_utc,
            source, original_url, canonical_url, article_text, summary,
            relevance_score, provider_payload_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "shared-news",
            "0700.HK",
            "Shared market story",
            "2026-02-02T09:00:00+00:00",
            "2026-02-02T09:05:00+00:00",
            "financial-times",
            "https://example.com/story",
            "https://example.com/story",
            "Tencent and Alibaba",
            None,
            0.9,
            "d" * 64,
        ),
    )
    connection.executemany(
        "INSERT INTO news_article_assets (article_id, ticker) VALUES (?, ?)",
        (("shared-news", "0700.HK"), ("shared-news", "9988.HK")),
    )


def test_empty_database_returns_registry_and_marks_all_data_unavailable(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.sqlite3"
    sqlite3.connect(path).close()

    connection = open_readonly_connection(path)
    try:
        snapshot = load_dashboard_snapshot(connection, DashboardFilters())
        metrics = build_asset_metrics(snapshot)

        assert len(snapshot.asset_registry) == 10
        assert not any(snapshot.table_availability.values())
        assert snapshot.analysis_rows.empty
        assert get_source_options(connection) == []
        assert get_date_bounds(connection) is None
        assert metrics["sentiment_score"].isna().all()
        assert set(metrics["market_data_status"]) == {"schema unavailable"}
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden_write (id INTEGER)")
    finally:
        connection.close()


def test_snapshot_filters_ticker_exchange_date_and_source(tmp_path: Path) -> None:
    path = tmp_path / "filtered.sqlite3"
    connection = initialize_database(path)
    try:
        _insert_post(
            connection, "in-window", "0700.HK", "lihkg",
            "2026-02-02T09:00:00+00:00",
        )
        _insert_post(
            connection, "wrong-source", "0700.HK", "telegram",
            "2026-02-02T10:00:00+00:00",
        )
        _insert_post(
            connection, "wrong-ticker", "9988.HK", "lihkg",
            "2026-02-02T11:00:00+00:00",
        )
        _insert_post(
            connection, "outside-date", "0700.HK", "lihkg",
            "2026-02-01T23:59:00+00:00",
        )
        _insert_analysis(
            connection,
            "in-window",
            "0700.HK",
            "social",
            "lihkg",
            "2026-02-02T09:00:00+00:00",
        )
        _insert_analysis(
            connection,
            "wrong-ticker",
            "9988.HK",
            "social",
            "lihkg",
            "2026-02-02T11:00:00+00:00",
        )
        _insert_market(connection, "0700.HK", "2026-02-02", 320.0)
        _insert_market(connection, "0700.HK", "2026-02-03", 321.0)
        connection.commit()
    finally:
        connection.close()

    connection = open_readonly_connection(path)
    try:
        snapshot = load_dashboard_snapshot(
            connection,
            DashboardFilters(
                exchange="HKEX",
                tickers=("0700.HK",),
                start_date=date(2026, 2, 2),
                end_date=date(2026, 2, 2),
                sources=("lihkg",),
            ),
        )

        assert get_source_options(connection) == ["lihkg", "telegram"]
        assert get_date_bounds(connection) == (
            date(2026, 2, 1),
            date(2026, 2, 3),
        )
        assert snapshot.asset_registry["ticker"].tolist() == ["0700.HK"]
        assert snapshot.social_counts.to_dict("records") == [
            {"ticker": "0700.HK", "social_mentions": 1}
        ]
        assert snapshot.social_total_count == 1
        assert snapshot.analysis_rows["source_id"].tolist() == ["in-window"]
        assert snapshot.market_rows["session_date"].tolist() == ["2026-02-02"]
    finally:
        connection.close()


def test_news_count_includes_shared_article_once_per_associated_ticker(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "news-counts.sqlite3")
    try:
        _insert_news(connection)
        connection.commit()

        snapshot = load_dashboard_snapshot(connection, DashboardFilters())

        counts = snapshot.news_counts.set_index("ticker")["news_articles"].to_dict()
        assert counts == {"0700.HK": 1, "9988.HK": 1}
        assert snapshot.news_total_count == 1
    finally:
        connection.close()


def test_asset_metrics_preserve_missing_data_and_evidence_backed_levels(
    tmp_path: Path,
) -> None:
    connection = initialize_database(tmp_path / "asset-metrics.sqlite3")
    try:
        _insert_post(
            connection,
            "measured-post",
            "0700.HK",
            "lihkg",
            "2026-02-02T09:00:00+00:00",
        )
        _insert_analysis(
            connection,
            "measured-post",
            "0700.HK",
            "social",
            "lihkg",
            "2026-02-02T09:00:00+00:00",
            stance="long",
            stance_evidence="I would go long.",
            support_level=300.0,
            support_evidence="Support is HKD 300.",
        )
        _insert_market(connection, "0700.HK", "2026-02-02", 320.0)
        connection.commit()

        snapshot = load_dashboard_snapshot(connection, DashboardFilters())
        metrics = build_asset_metrics(snapshot).set_index("ticker")

        assert metrics.loc["0700.HK", "latest_close"] == 320.0
        assert metrics.loc["0700.HK", "positive_count"] == 1
        assert metrics.loc["0700.HK", "sentiment_score"] == pytest.approx(0.6)
        assert metrics.loc["0700.HK", "support_level"] == 300.0
        assert metrics.loc["0700.HK", "support_evidence"] == "Support is HKD 300."
        assert metrics.loc["0700.HK", "trading_stance"] == "long"
        assert pd.isna(metrics.loc["9988.HK", "sentiment_score"])
        assert pd.isna(metrics.loc["9988.HK", "latest_close"])
        assert metrics.loc["9988.HK", "social_mentions"] == 0
        assert metrics.loc["9988.HK", "social_data_status"] == (
            "no social records for selected filters"
        )
    finally:
        connection.close()


def test_rankings_sort_scores_and_omit_unobserved_values() -> None:
    metrics = pd.DataFrame(
        [
            {
                "ticker": "0700.HK",
                "name": "Tencent",
                "social_mentions": 10,
                "sentiment_score": 0.7,
                "bullish_count": 3,
                "bearish_count": 0,
            },
            {
                "ticker": "9988.HK",
                "name": "Alibaba",
                "social_mentions": 30,
                "sentiment_score": -0.4,
                "bullish_count": 1,
                "bearish_count": 4,
            },
            {
                "ticker": "0005.HK",
                "name": "HSBC",
                "social_mentions": None,
                "sentiment_score": None,
                "bullish_count": None,
                "bearish_count": None,
            },
        ]
    )

    rankings = dashboard_rankings(metrics)

    assert rankings["mentions"]["ticker"].tolist() == ["9988.HK", "0700.HK"]
    assert rankings["positive_sentiment"]["ticker"].tolist() == ["0700.HK"]
    assert rankings["negative_sentiment"]["ticker"].tolist() == ["9988.HK"]
    assert rankings["bullish"]["ticker"].tolist() == ["0700.HK", "9988.HK"]
    assert rankings["bearish"]["ticker"].tolist() == ["9988.HK", "0700.HK"]


def test_engagement_comparison_handles_missing_metrics_with_baseline_weight() -> None:
    rows = pd.DataFrame(
        [
            {
                "analysis_id": "a",
                "source": "forum",
                "sentiment_score": 0.5,
                "views": None,
                "likes": None,
                "comments": None,
                "reposts": None,
            },
            {
                "analysis_id": "b",
                "source": "forum",
                "sentiment_score": -0.5,
                "views": 0,
                "likes": 0,
                "comments": 0,
                "reposts": 0,
            },
        ]
    )

    comparison = engagement_comparison(rows).iloc[0]

    assert comparison["record_count"] == 2
    assert comparison["unweighted_score"] == 0.0
    assert comparison["weighted_score"] == 0.0
