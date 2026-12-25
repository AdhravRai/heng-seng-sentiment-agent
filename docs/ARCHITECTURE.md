# Revised Architecture

## 1. Scope and non-goals

This is a production-oriented, reproducible pipeline for ten HKEX and KRX-listed assets. It is not a trading system and does not claim profitability.

Historical OHLCV is the model's backtest foundation. Social and news data are only available for periods for which genuine collected observations exist. The system must not create, interpolate, or synthesize historical social/news observations.

## 2. Module layout

```text
src/
  config/
  ingestion/
    market.py
    social/
      base.py
      lihkg.py
      naver.py
      telegram.py
  news/
  sentiment/
  features/
  forecasting/
  reporting/
  database/
  api/
  dashboard/
tests/
  unit/
  integration/
scripts/
data/
  raw/
  processed/
docs/
```

Modules communicate through typed Pydantic models and simple Python interfaces. There is no microservice boundary or oversized shared framework.

## Milestone 2 ingestion schemas

Market observations retain:

- ticker, exchange, provider symbol, source and currency
- exchange session date and UTC-normalized session close
- open, high, low, close, provider-adjusted close and volume
- retrieval timestamp and provider payload hash

The SQLite `market_observations` table is unique by
`(ticker, session_date, source)`. yfinance raw payloads are retained in
`raw_payloads`; `raw_payloads.payload_hash` prevents exact repeated payloads.

News articles retain headline, canonical and original URL, UTC publication and
collection timestamps, source, text/summary, relevance metadata and provider
payload hash. `news_article_assets` records every ticker associated with a
canonical article; SQLite enforces one article per canonical URL and unique
article/ticker links.

Each provider run is stored in `source_runs`, with availability, partial,
error or not-configured status, record counts and bounded error text.

Market ingestion scans the requested exchange-session window for missing dates.
It fetches from the earliest missing session through the end date, so subsequent
runs append new sessions, recover holes and backfill newly expanded lookback
windows without treating weekdays as trading days.

## 3. Persistence

SQLite is the initial and only database implementation. SQLAlchemy may be used for typed schema and migrations, but a repository abstraction or PostgreSQL migration layer will not be added before a real need exists.

Raw and transformed data are separated:

- `data/raw/` stores immutable provider payloads and collection metadata.
- `data/processed/` stores de-duplicated observations and feature tables.
- SQLite stores normalized records, provenance, source status, runs, and model metadata.

Raw provider payloads are append-only. Reprocessing does not overwrite them.

## 4. External provider boundaries

Each provider has an independent adapter:

- Market data
- LIHKG
- Telegram
- Naver Finance discussion board
- Exa
- FinBERT
- LLM structured extraction

An unavailable source must record `disabled`, `not_configured`, `restricted`, `error`, or `partial` status. Source failure must not prevent market ingestion, forecasting, API startup, or report generation for available sources.

Adapter implementations are selected through configuration, not by silent fallback to another source.

## 5. Data windows

The market history window and alternative-data window are deliberately independent:

- **OHLCV training window:** configured separately, for example 5 to 10 years, subject to provider availability.
- **Social collection window:** rolling, normally 10 days.
- **News collection window:** configured independently and kept within the same original collection and cutoff constraints.

Long historical models may use market features plus news/social features only where genuine observations exist. Missing alternative-data history is represented explicitly, not as zeros unless zero is a proven meaning. The default representation is unavailable or not collected.

Historical social features are unavailable unless real historical social observations have been collected for the relevant dates. The pipeline must not backfill them from later snapshots or fabricate posts.

## 6. Timestamp and timezone rules

Every social and news record retains:

- `published_at` or `written_at` exactly as provided
- `source_timezone` when supplied
- `published_at_utc`
- `collected_at_utc`
- `cutoff_at_utc`
- provenance URL and provider payload hash

All timestamps are normalized to timezone-aware UTC for joins and filtering. Provider timestamps with unresolved or ambiguous timezone data are rejected or marked invalid; they are never silently assumed to be UTC.

Exchange market calendars come from `exchange_calendars`:

- Hong Kong: `XHKG`
- South Korea: `XKRX`

Trading sessions use the exchange-local zone. HKEX data uses Asia/Hong_Kong and KRX data uses Asia/Seoul.

## 7. Temporal alignment

For a ticker at prediction cutoff C:

1. Use the latest exchange trading session with a confirmed close before C.
2. Construct market features only from prices whose session end is before C.
3. Include alternative observations with `published_at_utc < C`.
4. Exclude observations collected after C, even if the provider later exposes an older-looking publication timestamp.
5. Construct the target from the next exchange-specific session after C.

A cutoff is the end of the last fully known trading session unless a separate intraday cutoff is explicitly configured. The feature row cannot include information that was not available at C.

All joins are as-of joins on UTC publication times and exchange session dates. The final row stores `cutoff_at_utc`, `session_date`, `target_session_date`, and `feature_availability`.

## 8. Prediction target

The primary target is the next session close-to-close return:

`target = log(close[t+1] / close[t])`

An optional close-vs-open or adjusted-close target requires a separate design and must not share leakage assumptions with the close-to-close target. The implementation initially uses the log return.

## 9. Walk-forward validation

Splits are chronological and exchange-aware:

- rolling or expanding training window
- fixed validation window
- fixed test window
- no row may cross a split boundary by market session

The first test period is held out until training and validation are complete. Later folds train only on earlier sessions. Predictions are compared with true next-session returns after the sessions occur.

Walk-forward configuration must include fold count, minimum training sessions, validation sessions, test sessions, and calendar type.

## 10. Baselines and progressive models

Required model progression:

1. persistence baseline: predicted next-period return equals the latest observed log return
2. zero-return baseline
3. Ridge regression
4. simple Random Forest
5. XGBoost

Persistence and simple market baselines must be persisted and evaluated before complex models are enabled.

## 11. Ablation

The essential ablation compares:

- `market_only`
- `market_social`
- `market_news`
- `market_social_news`

The same splits, target, sample, and random seed must be used for every variant. Features unavailable in an old fold are excluded or explicitly imputed only from information available at the cutoff. Ablation is reported with MAE, RMSE, R², directional accuracy, and baseline deltas. No predictive improvement is claimed unless measured out of sample.

## 12. Feature availability and leakage rules

The feature table has availability status per source:

- `available`
- `not_collected`
- `source_failed`
- `no_observations`

A source cannot silently become available in the middle of a backtest. Social/news history is only usable after genuine collection began.

No market row may include:

- the target session close
- later volume
- later news or posts
- a rolling statistic computed with the target return
- future corporate-action or provider revisions

## 13. Sentiment and intelligence

FinBERT is used for five-way or score-compatible sentiment classification. An LLM extracts direction, position, support, resistance, target, horizon, confidence, and evidence.

Every extraction is Pydantic-validated. Null is required when evidence is absent. Sentiment, direction, and position remain separate fields.

## 14. APIs and dashboard

FastAPI and Streamlit call the same business services and database. They do not scrape or transform data directly.

The dashboard must display collection timestamps, cutoff timestamps, source status, prediction timestamp, actual close, and a clear forecast-vs-actual distinction.
