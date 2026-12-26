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
    source_post_id TEXT,
    ticker TEXT NOT NULL,
    asset_name TEXT NOT NULL,
    source TEXT NOT NULL,
    author_identifier TEXT,
    author_name TEXT,
    title TEXT,
    text TEXT NOT NULL,
    published_at_utc TEXT NOT NULL,
    published_at_original TEXT,
    source_timezone TEXT,
    collected_at_utc TEXT NOT NULL,
    likes INTEGER NOT NULL DEFAULT 0 CHECK (likes >= 0),
    comments INTEGER NOT NULL DEFAULT 0 CHECK (comments >= 0),
    reposts INTEGER NOT NULL DEFAULT 0 CHECK (reposts >= 0),
    views INTEGER NOT NULL DEFAULT 0 CHECK (views >= 0),
    follower_count INTEGER CHECK (follower_count IS NULL OR follower_count >= 0),
    dislikes INTEGER CHECK (dislikes IS NULL OR dislikes >= 0),
    reactions_json TEXT,
    original_url TEXT NOT NULL,
    provider_payload_hash TEXT NOT NULL,
    provider_run_id TEXT,
    source_metadata_json TEXT NOT NULL DEFAULT '{}',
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

CREATE TABLE IF NOT EXISTS financial_analyses (
    analysis_id TEXT PRIMARY KEY,
    record_type TEXT NOT NULL CHECK (record_type IN ('social', 'news')),
    source_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    exchange TEXT NOT NULL CHECK (exchange IN ('HKEX', 'KRX')),
    source TEXT NOT NULL,
    published_at_utc TEXT NOT NULL,
    analyzed_at_utc TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    sentiment_label TEXT NOT NULL CHECK (
        sentiment_label IN ('positive', 'negative', 'neutral')
    ),
    sentiment_confidence REAL NOT NULL CHECK (
        sentiment_confidence >= 0.0 AND sentiment_confidence <= 1.0
    ),
    sentiment_score REAL NOT NULL CHECK (
        sentiment_score >= -1.0 AND sentiment_score <= 1.0
    ),
    direction TEXT NOT NULL CHECK (
        direction IN ('bullish', 'bearish', 'neutral')
    ),
    direction_confidence REAL NOT NULL CHECK (
        direction_confidence >= 0.0 AND direction_confidence <= 1.0
    ),
    trading_stance TEXT CHECK (
        trading_stance IS NULL OR trading_stance IN ('long', 'short', 'hold', 'avoid')
    ),
    stance_evidence TEXT,
    support_level REAL CHECK (support_level IS NULL OR support_level > 0.0),
    support_currency TEXT,
    support_evidence TEXT,
    resistance_level REAL CHECK (resistance_level IS NULL OR resistance_level > 0.0),
    resistance_currency TEXT,
    resistance_evidence TEXT,
    evidence_text TEXT NOT NULL,
    extraction_confidence REAL NOT NULL CHECK (
        extraction_confidence >= 0.0 AND extraction_confidence <= 1.0
    ),
    model_name TEXT NOT NULL,
    UNIQUE (record_type, source_id, ticker),
    FOREIGN KEY (ticker) REFERENCES assets(ticker)
);

CREATE INDEX IF NOT EXISTS idx_financial_analyses_ticker_published
ON financial_analyses(ticker, published_at_utc);

CREATE INDEX IF NOT EXISTS idx_financial_analyses_source_published
ON financial_analyses(source, published_at_utc);

CREATE TABLE IF NOT EXISTS sentiment_daily_aggregates (
    ticker TEXT NOT NULL,
    exchange TEXT NOT NULL CHECK (exchange IN ('HKEX', 'KRX')),
    source TEXT NOT NULL,
    analysis_date TEXT NOT NULL,
    record_count INTEGER NOT NULL CHECK (record_count >= 1),
    sentiment_label TEXT NOT NULL CHECK (
        sentiment_label IN ('positive', 'negative', 'neutral')
    ),
    average_sentiment_score REAL NOT NULL CHECK (
        average_sentiment_score >= -1.0 AND average_sentiment_score <= 1.0
    ),
    average_confidence REAL NOT NULL CHECK (
        average_confidence >= 0.0 AND average_confidence <= 1.0
    ),
    total_weight REAL NOT NULL CHECK (total_weight > 0.0),
    PRIMARY KEY (ticker, exchange, source, analysis_date),
    FOREIGN KEY (ticker) REFERENCES assets(ticker)
);

CREATE INDEX IF NOT EXISTS idx_sentiment_daily_ticker_date
ON sentiment_daily_aggregates(ticker, analysis_date);

CREATE TABLE IF NOT EXISTS prediction_runs (
    run_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    data_cutoff_utc TEXT NOT NULL,
    method_version TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prediction_runs_created_at
ON prediction_runs(created_at_utc DESC, run_id DESC);

CREATE TABLE IF NOT EXISTS prediction_evaluations (
    run_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    feature_set TEXT NOT NULL CHECK (
        feature_set IN ('market_only', 'market_social', 'market_social_news')
    ),
    model_name TEXT NOT NULL CHECK (
        model_name IN ('persistence', 'ridge', 'random_forest')
    ),
    status TEXT NOT NULL CHECK (
        status IN ('available', 'insufficient_training', 'insufficient_evaluation')
    ),
    available_samples INTEGER NOT NULL CHECK (available_samples >= 0),
    evaluation_samples INTEGER NOT NULL CHECK (evaluation_samples >= 0),
    mae REAL CHECK (mae IS NULL OR mae >= 0.0),
    rmse REAL CHECK (rmse IS NULL OR rmse >= 0.0),
    r2 REAL,
    directional_accuracy REAL CHECK (
        directional_accuracy IS NULL
        OR (directional_accuracy >= 0.0 AND directional_accuracy <= 1.0)
    ),
    directional_coverage REAL CHECK (
        directional_coverage IS NULL
        OR (directional_coverage >= 0.0 AND directional_coverage <= 1.0)
    ),
    selection_samples INTEGER NOT NULL DEFAULT 0 CHECK (selection_samples >= 0),
    selection_mae REAL CHECK (selection_mae IS NULL OR selection_mae >= 0.0),
    selection_rmse REAL CHECK (selection_rmse IS NULL OR selection_rmse >= 0.0),
    error_message TEXT,
    PRIMARY KEY (run_id, ticker, feature_set, model_name),
    FOREIGN KEY (run_id) REFERENCES prediction_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_prediction_evaluations_run_ticker
ON prediction_evaluations(run_id, ticker, feature_set, model_name);

CREATE TABLE IF NOT EXISTS price_predictions (
    run_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'available',
            'baseline_only_insufficient_history',
            'missing_market_data',
            'calendar_unavailable',
            'invalid_model_output'
        )
    ),
    last_session_date TEXT,
    prediction_session_date TEXT,
    last_observed_price REAL CHECK (
        last_observed_price IS NULL OR last_observed_price > 0.0
    ),
    predicted_return REAL CHECK (
        predicted_return IS NULL OR predicted_return > -1.0
    ),
    predicted_next_price REAL CHECK (
        predicted_next_price IS NULL OR predicted_next_price > 0.0
    ),
    predicted_direction TEXT CHECK (
        predicted_direction IS NULL
        OR predicted_direction IN ('bullish', 'bearish', 'neutral')
    ),
    model_used TEXT,
    feature_set TEXT,
    prediction_timestamp_utc TEXT NOT NULL,
    data_cutoff_utc TEXT NOT NULL,
    evaluation_mae REAL CHECK (
        evaluation_mae IS NULL OR evaluation_mae >= 0.0
    ),
    evaluation_rmse REAL CHECK (
        evaluation_rmse IS NULL OR evaluation_rmse >= 0.0
    ),
    evaluation_r2 REAL,
    evaluation_directional_accuracy REAL CHECK (
        evaluation_directional_accuracy IS NULL
        OR (
            evaluation_directional_accuracy >= 0.0
            AND evaluation_directional_accuracy <= 1.0
        )
    ),
    evaluation_directional_coverage REAL CHECK (
        evaluation_directional_coverage IS NULL
        OR (
            evaluation_directional_coverage >= 0.0
            AND evaluation_directional_coverage <= 1.0
        )
    ),
    evaluation_samples INTEGER NOT NULL DEFAULT 0 CHECK (evaluation_samples >= 0),
    message TEXT,
    PRIMARY KEY (run_id, ticker),
    FOREIGN KEY (run_id) REFERENCES prediction_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (ticker) REFERENCES assets(ticker)
);

CREATE INDEX IF NOT EXISTS idx_price_predictions_ticker_timestamp
ON price_predictions(ticker, prediction_timestamp_utc);
"""
