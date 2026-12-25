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

### Unimplemented areas

This milestone does not implement social scraping, sentiment models, forecasting,
FastAPI, or Streamlit.

## Verification decisions

Foundation tests run under Python 3.11 and use temporary SQLite databases. No live provider credentials or external network calls are required.
