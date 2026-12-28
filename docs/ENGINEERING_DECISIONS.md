# Engineering Decisions

## Milestone 1 implementation decisions

### UTC-aware domain timestamps

Social and news timestamps are timezone-aware in Pydantic models and are normalized to UTC. Naive datetimes are rejected.

### SQLite initialization

SQLite is the first and only persistence implementation. Foreign keys and WAL mode are enabled during initialization. The asset registry is seeded into SQLite with an idempotent upsert.

### Settings

Pydantic Settings loads only application configuration and optional credentials from environment variables or `.env`. Secrets use `SecretStr` and are never rendered in settings repr output.

### Provider independence

Domain models for assets, social posts, news, source runs, and raw payloads contain no provider SDK types or provider-specific imports.

### Initial schema

The initial schema separates immutable raw payloads, normalized social posts, normalized news articles, source runs, and the asset registry. Provider payloads remain append-only at the application layer.

### Market provider

Milestone 2 uses yfinance for initial OHLCV ingestion. yfinance is an unofficial
provider, can revise or omit observations, and may change response availability,
so raw payloads and provider payload hashes are retained and all normalized records
carry retrieval and provenance metadata.

Exchange session dates are checked against `exchange_calendars` (`XHKG` and `XKRX`);
calendar rows are not generated from calendar days. Session close timestamps use
the exchange calendar and normalize to UTC. `Close` is unadjusted and `Adj Close`
is provider-supplied adjustment data; no adjusted field is inferred when absent.

### News provider

The Exa official Python SDK (`exa-py`) is the news adapter. Searches use company
name, ticker, exchange symbol, and financial keywords. API credentials come only
from `EXA_API_KEY`. Results require timezone-aware publication timestamps, canonical
URLs are de-duplicated, and articles are persisted only when a valid normalized
record can be created.

Exa relevance scores are provider metadata, not model confidence. Retries are
bounded and 429/5xx responses receive backoff. Caller-side timeout enforcement
prevents an unbounded ingestion wait.

The Exa SDK's current `request()` implementation does not expose a timeout
parameter and raises `ValueError` for HTTP errors. The adapter subclasses its
transport method to pass a timeout directly to `requests`, preserving the SDK's
search request construction and exception shape while making network waits bounded.
Transient HTTP 429/5xx responses, connection failures and request timeouts are
retried with bounded exponential backoff; authentication and invalid-request
responses are not retried. Article/ticker membership is stored separately from
the unique canonical article record.

### Social ingestion

Milestone 3 uses three public Apify Store Actors:
`claude_code_reviewer/lihkg-scraper-en` for LIHKG,
`hgservices/naver-stock-discussion-scraper` for Naver stock boards, and
`lofomachines/telegram-keyword-search-scraper` for public Telegram keyword
search. LIHKG and Telegram are queried for Hong Kong assets; Naver and Telegram
are queried for South Korean assets. Public Actor pages document these schemas,
but no paid run or live dataset response was tested.

The adapter uses Apify's REST API because `requests` is already a project
dependency. It starts a run with `maxTotalChargeUsd`, polls run status, and reads
the default dataset in pages. GET operations and explicit 429 responses receive
bounded retries. Actor-creation requests are not retried after ambiguous network
or 5xx errors because a retry could start a second billable run. The collection
command requires `--allow-paid-runs`; its configured maximum charge is divided
among the four actor runs.

The `social_posts` table stores one normalized row per source/ticker/provider
post ID, falling back to canonicalized source URL when no ID exists. The exact
provider URL is retained. Original provider timestamps and source timezone are
retained alongside UTC
publication and post-response retrieval times. Available engagement values are
normalized; other actor fields remain in structured metadata and raw payloads.
Existing social tables receive additive columns through database initialization.

Provider-side date filters are only prefilters: the adapter applies a strict
local UTC lookback and rejects naive, malformed, or future publication
timestamps. Naver's `dateFrom` uses Korea local dates. LIHKG's date filter is
based on thread activity, so old threads can be returned and excluded locally.
Telegram discovery is keyword-based, not based on a curated financial channel
list.

### Financial NLP and intelligence

Milestone 4 analyzes only normalized records already stored in SQLite and does
not alter raw payloads or source records. Sentiment classification supports an
optional OpenAI-compatible hosted endpoint configured by `LLM_API_KEY`,
`LLM_BASE_URL`, and `LLM_MODEL`. A provider failure disables further hosted
requests for that run and switches remaining records to the deterministic
financial lexicon. Without LLM configuration, cached FinBERT is loaded only from
local files (`local_files_only=True`); `torch` and `transformers` are optional
dependencies under the `finbert` extra. No model weights are downloaded
automatically. If the runtime or cache is unavailable, the lexicon is selected.
Its confidence values are heuristic and its limited vocabulary is not equivalent
to a trained model.

Configured company names, provider symbols, tickers, and discussion codes are
matched with token boundaries. If a ticker alias maps to multiple assets, that
alias is ignored rather than creating ambiguous associations. News analysis
reads all links from `news_article_assets`, and may also associate other assets
whose configured aliases occur in the article text.

Sentiment and market direction are separate outputs. Direction and trading
stance use conservative explicit phrase rules; conflicting cues resolve to
neutral/no stance. Support and resistance are accepted only when the source
text explicitly labels a numeric value. Conflicting values are left null and
currency is retained only if explicitly present. The evidence excerpt and full
analysis input text are stored with each result.

`financial_analyses` is uniquely keyed by `(record_type, source_id, ticker)`.
Analysis results use deterministic IDs and transactional upserts, making repeat
analysis idempotent without modifying source rows. Daily aggregates are
recomputed from persisted analyses and grouped by ticker, exchange, source, and
UTC publication date. Engagement weight is
`min(1 + ln(1 + views + 3*likes + 5*comments + 8*reposts)/10, 2)`;
missing metrics contribute zero engagement (weight 1). The cap bounds any
single social record's influence. News has no engagement and therefore uses
the baseline weight.

`analyze sentiment` stores sentiment only; `analyze all` additionally extracts
direction, stance, support, and resistance. Neither command triggers data ingestion. Hosted sentiment inference is used only
when explicitly configured; direction, stance, support, and resistance remain
rule-based.

### Exchange-wise dashboard

Milestone 5 provides a separate Streamlit dashboard over existing SQLite
records. Query functions use read-only SQLite connections and the dashboard
does not initialize schema, trigger ingestion, or make external requests.
Pandas prepares display metrics and Plotly renders the charts. Empty or missing
tables and missing per-asset observations remain distinguishable from observed
zero values. The displayed market price is provider-reported unadjusted `Close`;
support, resistance, and stance are shown only alongside persisted evidence.
Sentiment and social summaries depend on the persisted analyses and available
engagement fields. Persisted forecasts are displayed separately and are not
investment recommendations.

### Next-session price prediction

Milestone 6 adds a local, persisted prediction pipeline. It uses unadjusted
yfinance `Close` and targets the next exchange-calendar session's simple return
(`next Close / origin Close - 1`); next-session price is converted from that
return. XHKG and XKRX session calendars provide the target date and official
close. The input store is read without making provider or hosted-model calls.

Backward-looking market features are 1/5/20-session returns, 5/20-session
moving-average gaps and volatility, the one-session difference in
`log1p(volume)`, and 14-period Wilder RSI. The log-volume difference avoids the
unbounded spikes of percent changes when previous volume is near zero. Ridge
uses a `StandardScaler` pipeline fitted independently on each training fold.
The model comparisons are `market_only`, `market_social`, and
`market_social_news`. Social/news analysis is available to an origin only if
publication, source collection, and analysis timestamps are all at or before
the origin cutoff. Features with missing values are not filled; as a result,
feature-set sample counts may differ. Within each asset/feature set, persistence,
Ridge, and Random Forest use identical validation and final test samples. No
synthetic observations or imputed sentiment are used.

Evaluation has an expanding chronological validation period followed by a
fixed final chronological holdout: 60 initial training observations, 20-row
validation blocks, and a final 20-row test block by default. The minimum
training and evaluation counts are configurable from the CLI. Every fold checks
that its training labels do not extend past the first test origin. Forecast
model/feature-set selection uses validation MAE (then validation RMSE and stable
feature/model ordering); final holdout outcomes do not participate in selection.
The zero-return persistence baseline, scaled Ridge, and fixed-seed Random Forest
are evaluated. Final-holdout MAE, RMSE, R², directional accuracy, and
directional coverage are persisted per ticker only; no synthetic pooled `ALL`
row or unnormalized cross-currency price error average is created.

Directional labels use the same ±0.0001 simple-return neutral band for actual
and predicted returns. Directional accuracy is conditional on non-neutral
predictions; coverage is the share of predictions outside the band. If a model
predicts only neutral returns (as persistence does), accuracy is null and
coverage is zero. Metrics remain null when sample thresholds are unmet. No
confidence interval or uncertainty estimate is claimed.

Runs, model parameters, feature definitions, evaluation metrics, and per-asset
forecasts are stored in `prediction_runs`, `prediction_evaluations`, and
`price_predictions`. Scikit-learn is a required dependency; XGBoost is not used.
Use `python -m heng_seng_agent.cli predict run`, optionally with
`--min-training-samples`, `--min-evaluation-samples`, and `--db-path`. The
dashboard reads the latest stored run through its read-only SQLite connection.

Important limitation: yfinance historical data has no point-in-time vintage.
The backtest treats a validated bar as available at its official session close,
and provider revisions cannot be reconstructed. Sentiment is gated by its
stored publication, collection, and analysis timestamps, but strict point-in-time
market history cannot be established from this provider. Forecast results are
research outputs, not investment advice or evidence of profitability. If the
database does not contain usable market observations, the run persists
unavailable statuses rather than emitting prices.

### Remaining unimplemented areas

FastAPI remains outside the completed milestones. FinBERT inference requires a
locally cached model and installed optional dependencies. The lexicon fallback
is suitable only as a transparent baseline, not for production financial
decisions. Hosted LLM sentiment is optional and depends on provider availability,
response compatibility, credentials, and the provider's data-retention terms.

## Verification decisions

Unit tests run under Python 3.11 and use temporary SQLite databases with mocked
provider responses. They do not require live credentials. No live social Actor
run is claimed.
