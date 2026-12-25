# Heng Seng Sentiment Price Prediction Agent

This repository implements Milestone 1 project foundation and Milestone 2 market/news ingestion.

## Requirements

- Python 3.11+
- SQLite

## Setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
copy .env.example .env
```

Do not place real credentials in `.env.example`. Credentials are loaded from environment variables and `.env` is ignored by Git.

## Run the foundation entry point

```powershell
python -m heng_seng_agent.main
```

This initializes SQLite and verifies that all ten configured assets exist. It does not collect data or make external API calls.

## Ingest market data

```powershell
python -m heng_seng_agent.cli ingest market
python -m heng_seng_agent.cli ingest market --lookback-days 365
```

The market adapter uses yfinance for OHLCV. The default lookback is controlled by
`MARKET_LOOKBACK_DAYS`. Each successful session is stored once per ticker, source,
and exchange session date. Missing observations are skipped; unavailable or failed
provider responses are never replaced with fabricated data.

By default, `Close` and `Adj Close` are preserved separately. `Close` is the
provider's unadjusted close and `Adj Close` is the adjustment reported by yfinance.
When yfinance does not provide an adjusted value, the field remains null.

## Ingest news

```powershell
python -m heng_seng_agent.cli ingest news
python -m heng_seng_agent.cli ingest news --lookback-days 30
python -m heng_seng_agent.cli ingest all --lookback-days 365
```

Set `EXA_API_KEY` in the environment or `.env`; credentials are never committed.
Without a key, news ingestion records a `not_configured` run and returns without
making a search request.

## Tests

```powershell
python -m pytest
```

Live external integration tests are excluded from normal pytest runs and marked
with `integration`. Run them explicitly only after setting both the opt-in flag
and a valid key:

```powershell
$env:EXA_API_KEY="..."
$env:RUN_LIVE_INTEGRATION="1"
python -m pytest tests/integration -m integration
Remove-Variable EXA_API_KEY
Remove-Variable RUN_LIVE_INTEGRATION
```
