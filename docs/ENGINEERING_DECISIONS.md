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

### Unimplemented areas

This milestone does not implement social scraping, Exa, sentiment models, forecasting, FastAPI, or Streamlit.

## Verification decisions

Foundation tests run under Python 3.11 and use temporary SQLite databases. No live provider credentials or external network calls are required.
