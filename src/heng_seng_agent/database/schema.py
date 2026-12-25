from __future__ import annotations

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS assets (
    ticker TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    exchange TEXT NOT NULL CHECK (exchange IN ('HKEX', 'KRX')),
    exchange_calendar TEXT NOT NULL CHECK (exchange_calendar IN ('XHKG', 'XKRX')),
    timezone TEXT NOT NULL,
    currency TEXT NOT NULL CHECK (currency IN ('HKD', 'KRW')),
    provider_symbol TEXT NOT NULL,
    discussion_code TEXT
);

CREATE TABLE IF NOT EXISTS source_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    ticker TEXT,
    status TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    completed_at_utc TEXT,
    records_collected INTEGER NOT NULL DEFAULT 0 CHECK (records_collected >= 0),
    error_message TEXT,
    provider_run_id TEXT
);

CREATE TABLE IF NOT EXISTS raw_payloads (
    payload_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    payload_hash TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    collected_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS social_posts (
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
);

CREATE INDEX IF NOT EXISTS idx_social_posts_ticker_published
ON social_posts(ticker, published_at_utc);

CREATE TABLE IF NOT EXISTS news_articles (
    article_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    headline TEXT NOT NULL,
    published_at_utc TEXT NOT NULL,
    collected_at_utc TEXT NOT NULL,
    source TEXT NOT NULL,
    original_url TEXT NOT NULL,
    canonical_url TEXT NOT NULL,
    article_text TEXT,
    summary TEXT,
    relevance_score REAL NOT NULL CHECK (relevance_score >= 0.0 AND relevance_score <= 1.0),
    provider_payload_hash TEXT NOT NULL,
    FOREIGN KEY (ticker) REFERENCES assets(ticker)
);

CREATE TABLE IF NOT EXISTS news_article_assets (
    article_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    PRIMARY KEY (article_id, ticker),
    FOREIGN KEY (article_id) REFERENCES news_articles(article_id) ON DELETE CASCADE,
    FOREIGN KEY (ticker) REFERENCES assets(ticker)
);

CREATE INDEX IF NOT EXISTS idx_news_articles_ticker_published
ON news_articles(ticker, published_at_utc);

CREATE INDEX IF NOT EXISTS idx_news_article_assets_ticker
ON news_article_assets(ticker, article_id);

CREATE TABLE IF NOT EXISTS market_observations (
    observation_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    exchange TEXT NOT NULL,
    provider_symbol TEXT NOT NULL,
    source TEXT NOT NULL,
    session_date TEXT NOT NULL,
    session_close_utc TEXT NOT NULL,
    open REAL NOT NULL CHECK (open > 0),
    high REAL NOT NULL CHECK (high > 0),
    low REAL NOT NULL CHECK (low > 0),
    close REAL NOT NULL CHECK (close > 0),
    adjusted_close REAL CHECK (adjusted_close IS NULL OR adjusted_close > 0),
    volume INTEGER NOT NULL CHECK (volume >= 0),
    currency TEXT NOT NULL,
    retrieved_at_utc TEXT NOT NULL,
    provider_payload_hash TEXT NOT NULL,
    UNIQUE (ticker, session_date, source),
    FOREIGN KEY (ticker) REFERENCES assets(ticker)
);

CREATE INDEX IF NOT EXISTS idx_market_observations_ticker_date
ON market_observations(ticker, session_date);
"""
