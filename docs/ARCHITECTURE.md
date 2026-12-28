# Revised Architecture

## 1. Scope and non-goals

This is a production-oriented, reproducible pipeline for ten HKEX and KRX-listed assets. It is not a trading system and does not claim profitability.

Historical OHLCV is the model's backtest foundation. Social and news data are only available for periods for which genuine collected observations exist. The system must not create, interpolate, or synthesize historical social/news observations.

## 2. Module layout

```text
src/heng_seng_agent/
  config/
  database/
  domain/
  analysis.py
  ingestion/
    market.py
    news.py
    apify.py
    social.py
    social_normalizers.py
  nlp/
    sentiment.py
    intelligence.py
  prediction/
    features.py
    evaluation.py
    service.py
  dashboard/
    queries.py
    metrics.py
    app.py
  # API remains planned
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

Social posts retain source/ticker, actor post ID, original source URL, title/text,
author fields, original publication timestamp and timezone, UTC publication and
retrieval times, available engagement metrics, reactions, actor run ID, payload
hash and structured actor metadata. Actor dataset rows are retained in
`raw_payloads`, including rows that cannot be normalized; associated ticker is
part of the payload hash. A normalized post is keyed by source, ticker and
provider post ID (canonicalized source URL when an actor supplies no ID), so
repeated search hits and runs do not create duplicates. This preserves separate
LIHKG replies that share their parent thread URL.
Additive initialization migrates existing `social_posts` tables without
discarding existing rows.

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
- LIHKG and public Telegram keyword search for Hong Kong
- Naver Finance discussion and public Telegram keyword search for Korea
- Exa
- sentiment classification using an optional OpenAI-compatible hosted model,
  cached local FinBERT when available, or the deterministic financial lexicon
- rule-based financial intelligence extraction

An unavailable source must record `disabled`, `not_configured`, `restricted`, `error`, or `partial` status. Source failure must not prevent market ingestion, forecasting, API startup, or report generation for available sources.

Adapter implementations are selected through configuration, not by silent fallback to another source.

Financial text analysis is a separate service. When all three LLM settings are
configured, it can call an OpenAI-compatible hosted chat-completions endpoint
for sentiment only. A provider failure disables further hosted calls for that
analysis run and falls back to the deterministic financial lexicon. Without LLM
configuration, it tries cached FinBERT weights and otherwise reports selection
of the lexicon fallback. FinBERT weights are never downloaded automatically.
Direction, stance, support, and resistance remain rule-based extractions.

Social collection uses Apify's REST API to start actor runs, poll run status and
page through returned datasets. Paid execution requires the explicit CLI
`--allow-paid-runs` option. A combined charge cap is divided across the four
actor runs and passed as Apify's `maxTotalChargeUsd`. Retries are bounded;
actor-creation requests are not retried after ambiguous connection or server
failures to avoid accidentally starting duplicate paid runs.

## 5. Data windows

The market history window and alternative-data window are deliberately independent:

- **OHLCV training window:** configured separately, for example 5 to 10 years, subject to provider availability.
- **Social collection window:** rolling, normally 10 days.
- **News collection window:** configured independently and kept within the same original collection and cutoff constraints.

Long historical models may use market features plus news/social features only where genuine observations exist. Missing alternative-data history is represented explicitly, not as zeros unless zero is a proven meaning. The default representation is unavailable or not collected.

Historical social features are unavailable unless real historical social observations have been collected for the relevant dates. The pipeline must not backfill them from later snapshots or fabricate posts.

## 6. Timestamp and timezone rules

Every social and news record retains:

- the original publication timestamp string and `source_timezone` when supplied
- `published_at_utc`
- `collected_at_utc`
- provenance URL and provider payload hash

All timestamps are normalized to timezone-aware UTC for joins and filtering. Provider timestamps with unresolved or ambiguous timezone data are rejected or marked invalid; they are never silently assumed to be UTC.

Social ingestion samples retrieval time after receiving actor datasets and applies
the configured UTC lookback locally. Naver's date input is calculated in Korea
time; the LIHKG activity filter and Telegram date input are provider-side
prefilters, not authoritative publication timestamps. Returned publication times
are validated independently.

Exchange market calendars come from `exchange_calendars`:

- Hong Kong: `XHKG`
- South Korea: `XKRX`

Trading sessions use the exchange-local zone. HKEX data uses Asia/Hong_Kong and KRX data uses Asia/Seoul.

## 7. Temporal alignment

For a ticker at historical origin cutoff C:

1. Use the origin session's completed market close.
2. Build technical features from that session and earlier exchange sessions only.
3. Include sentiment only when source publication, source collection, and analysis timestamps are at or before C.
4. Build the target from the next exchange-specific session's unadjusted close.

At inference time C is a single UTC-aware clock sample after SQLite reads. The
forecast target is the next exchange session after the most recent valid stored
session. No future source timestamps or missing observations are filled.
Historical yfinance bars are treated as available at their official closes;
yfinance does not expose point-in-time revisions, so this is a documented
backtest limitation.

All sentiment joins are as-of joins on UTC publication, collection, and analysis
times. Feature frames retain the origin `session_date`, next
`target_session_date`, and origin timestamp; persisted prediction rows retain
prediction and data-cutoff UTC timestamps.

## 8. Prediction target

The implemented target is the next session close-to-close simple return:

`target = close[t+1] / close[t] - 1`

Predicted price is `close[t] * (1 + predicted_return)`. It uses unadjusted
provider `Close`; adjusted close is not substituted.

## 9. Walk-forward validation

Splits are chronological:

- expanding training window with 60 initial usable observations by default
- fixed 20-observation test blocks by default
- no training target session may extend beyond a test origin

Predictions are compared with persisted target observations after those sessions
occur. At least 20 test predictions are required before metrics are reported by
default; CLI thresholds can be changed.

Walk-forward configuration must include fold count, minimum training sessions, validation sessions, test sessions, and calendar type.

## 10. Baselines and progressive models

Required model progression:

1. zero-return persistence baseline
2. scaled Ridge regression
3. deterministic Random Forest

XGBoost is not included. Model parameters, feature definitions, and evaluation
records are persisted in SQLite.

## 11. Ablation

The implemented ablation compares:

- `market_only`
- `market_social`
- `market_social_news`

Every set uses chronological folds and the same target definition. Missing
features are not imputed, so the usable samples can differ across feature sets;
sample counts accompany all metrics. Evaluation includes MAE, RMSE, R² and
directional accuracy. No predictive improvement is claimed unless measured
out of sample.

## 12. Feature availability and leakage rules

Missing feature values remain null and complete-case filtering prevents a
missing source from silently becoming a zero-valued observation. Social/news
history is usable only after genuine collection and analysis timestamps.

No market row may include:

- the target session close
- later volume
- later news or posts
- a rolling statistic computed with the target return
- future corporate-action or provider revisions

## 13. Sentiment and intelligence

The analysis service classifies positive, negative, and neutral sentiment
with confidence and score. It uses a configured OpenAI-compatible hosted model
when all LLM settings are present; if the provider fails, it falls back to the
deterministic financial lexicon for the remainder of that run. Without LLM
configuration, it uses cached FinBERT when available and otherwise reports the
lexicon fallback. Lexicon confidence values are heuristic. It associates text with
configured assets using boundary-aware ticker and company-name aliases; aliases
that collide across assets are ignored.

Direction and trading stance are separate, conservative rule-based extractions.
Support and resistance are persisted only when a numeric value is explicitly
labelled in the source and is not ambiguous. Every result is Pydantic-validated
and retains source ID, ticker, publication/analysis timestamps, model/input
provenance, and evidence. Daily aggregates are grouped by ticker, exchange,
source, and UTC publication date; logarithmic social-engagement weights are
capped so a single record has bounded influence.

## 14. Dashboard and API status

The implemented user interface is a Streamlit dashboard over the persisted SQLite
database. It uses read-only query functions and does not trigger ingestion or
mutate source records. A FastAPI service is not implemented in this release.

The dashboard displays source availability and freshness, exchange-wise asset
metrics, evidence-backed intelligence, and persisted prediction/evaluation
records when available.
