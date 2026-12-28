# Heng Seng Sentiment Price Prediction Agent

This repository implements a financial research pipeline for market,
news, and social-data ingestion; local financial text analysis;
next-session forecasting; SQLite persistence; and a read-only
exchange-wise Streamlit intelligence dashboard.

## Submission snapshot and known limitations

The local SQLite database was audited on 28 December 2026. Direct table
counts reported 10 configured assets, 2,450 market observations, 117
social posts, 177 news articles, 179 news-to-asset mappings, 346
financial analysis rows, 236 daily sentiment aggregates, 194 raw
provider payloads, 11 prediction runs, 110 price predictions, 999
prediction evaluation rows, and 55 source ingestion runs. The database
itself is local and is not included in this source repository.

These are raw table row counts, not necessarily unique external items or
ticker-level mentions. A news article may map to multiple assets.
Dashboard totals may differ because dashboard metrics and filters can
use different query scopes or ticker-level associations.

The stored social coverage is incomplete: Hong Kong records in the
audited source-coverage review came from Telegram only (no LIHKG rows),
while South Korea had sparse Naver and Telegram coverage. Only six of
ten assets had any social records in the earlier source-coverage audit.
Consequently, the `market_social` and `market_social_news` prediction
feature sets did not have enough point-in-time historical overlap to
train for the assets in the latest documented evaluation. Do not
interpret configured adapters as proof of successful live collection.

The market-only feature set had approximately 202--225 usable samples
per asset and a 20-observation final holdout. Its final-holdout
R-squared values were negative in the latest documented evaluation. This
implementation demonstrates the forecasting and chronological evaluation
workflow, but does not establish predictive edge or profitability. The
hosted LLM sentiment provider also failed to return a usable response in
the latest observed analysis run; remaining records used the
deterministic `financial-lexicon-v1` fallback, whose confidence values
are heuristic.

The latest user-run full test result was `184 passed, 1 deselected` in
12.46 seconds (Python 3.11, 28 December 2026). No additional API
spending or actor runs were performed for this submission snapshot. See
[docs/SUBMISSION_STATUS.md](docs/SUBMISSION_STATUS.md) for requirement
coverage and
[docs/FINAL_SUBMISSION_RUNBOOK.md](docs/FINAL_SUBMISSION_RUNBOOK.md) for
zero-ingestion final checks.

## Requirements

-   Python 3.11+
-   SQLite

## Setup

``` powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
copy .env.example .env
```

Do not place real credentials in `.env.example`. Credentials are loaded
from environment variables and `.env` is ignored by Git.

## Run the foundation entry point

``` powershell
python -m heng_seng_agent.main
```

This initializes SQLite and verifies that all ten configured assets
exist. It does not collect data or make external API calls.

## Ingest market data

``` powershell
python -m heng_seng_agent.cli ingest market
python -m heng_seng_agent.cli ingest market --lookback-days 365
```

The market adapter uses yfinance for OHLCV. The default lookback is
controlled by `MARKET_LOOKBACK_DAYS`. Each successful session is stored
once per ticker, source, and exchange session date. Missing observations
are skipped; unavailable or failed provider responses are never replaced
with fabricated data.

By default, `Close` and `Adj Close` are preserved separately. `Close` is
the provider's unadjusted close and `Adj Close` is the adjustment
reported by yfinance. When yfinance does not provide an adjusted value,
the field remains null.

## Ingest news

``` powershell
python -m heng_seng_agent.cli ingest news
python -m heng_seng_agent.cli ingest news --lookback-days 30
python -m heng_seng_agent.cli ingest all --lookback-days 365
```

Set `EXA_API_KEY` in the environment or ignored `.env` file; credentials
are never committed. Without a key, news ingestion records a
`not_configured` run and returns without making a search request. The
`ingest all` command may invoke multiple configured external providers;
review its effects and costs before running it.

## Ingest public social posts

Configure `APIFY_API_TOKEN` in the environment or ignored `.env` file.
The current source mapping is LIHKG and public Telegram keyword search
for Hong Kong, and Naver stock discussions and public Telegram keyword
search for South Korea. The collection window defaults to ten days.

Social collection starts paid Apify Actors. It is disabled unless
explicitly authorized on the command line. Each invocation runs four
Actors (one LIHKG, one Naver, and one Telegram search per exchange);
`--max-total-charge-usd` is divided among those runs and sent as Apify's
per-run maximum charge:

``` powershell
python -m heng_seng_agent.cli ingest social
python -m heng_seng_agent.cli ingest social --social-lookback-days 10 `
  --max-results-per-query 10 --max-total-charge-usd 1.00 --allow-paid-runs
python -m heng_seng_agent.cli ingest all --allow-paid-runs
```

Without `--allow-paid-runs`, no actor is started and the CLI returns a
disabled status. Use `--social-lookback-days`, `--max-results-per-query`
(10--3,000), and `--max-total-charge-usd` to adjust the request.
`SOCIAL_COLLECTION_WINDOW_DAYS`, `SOCIAL_MAX_RESULTS_PER_QUERY`, and
`APIFY_MAX_TOTAL_CHARGE_USD` provide defaults. The Apify token is sent
as an authorization header and is not included in URLs or logs.

Social records are keyed by source, ticker, and provider post ID
(canonicalized source URL when an actor does not expose an ID). The
exact source URL is preserved. The database keeps the source post ID,
original timestamp string and timezone, UTC publication and retrieval
times, title/text, available engagement fields, provider run ID, payload
hash, and structured source metadata. Unmodified actor rows are also
retained in `raw_payloads`, associated with ticker where identified.
Repeated collection upserts normalized rows rather than creating
duplicates. Missing URLs, malformed or timezone-naive timestamps, and
future publication times are not persisted as posts; actor rows and
source-level failures remain visible in ingestion summaries.

The integrations use public Actor Store input/output documentation; no
paid actor run or returned live dataset has been verified for this
release. LIHKG, Naver, and Telegram Actors are community providers, not
official exchange or platform feeds. Review current Actor pricing,
terms, permissions, and output behavior before enabling a paid run.
Telegram keyword discovery is not a curated channel universe, and
LIHKG's date filter is based on thread activity; the ingestion layer
applies a strict publication-time window to returned rows.

## Analyze stored financial text

Analysis reads normalized social posts and Exa articles already stored
in SQLite. It does not call Exa or Apify. If an OpenAI-compatible LLM is
configured, source text is sent to that provider for sentiment
classification.

``` powershell
python -m heng_seng_agent.cli analyze sentiment
python -m heng_seng_agent.cli analyze all --db-path data/heng_seng_agent.sqlite3
```

`analyze sentiment` classifies sentiment only. `analyze all` also
extracts direction, explicit trading stance, support, and resistance
evidence.

An optional OpenAI-compatible sentiment provider can be configured in
`.env`:

``` env
LLM_API_KEY=your_provider_api_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b
```

When all three LLM settings are present, the CLI uses that model for
sentiment. If the provider returns an error or invalid response, it
switches to the local financial lexicon for the remaining records in
that analysis run and reports the fallback. The API key is never written
to analysis rows or logs. Review your provider's data-retention terms
before sending source text to it.

FinBERT is optional. Install its runtime dependencies with
`python -m pip install -e ".[finbert,test]"` and make the model weights
available locally. `FINBERT_MODEL_PATH` defaults to `ProsusAI/finbert`;
`--model-path` can override it. Model/tokenizer loading uses local files
only and never downloads weights. When the dependencies or cached model
are unavailable, the command reports that it selected the deterministic
`financial-lexicon-v1` fallback. That fallback is intentionally small
and its confidence values are heuristics, not calibrated probabilities
or a replacement for FinBERT or an LLM.

Ticker/company matching uses configured company names and boundary-aware
ticker aliases. Conflicting aliases are ignored. Direction is extracted
separately from sentiment; conflicting direction cues resolve to
neutral. Trading stance, support, and resistance are stored only when
explicit text evidence is found. Ambiguous or unsupported price levels
remain null; an absent currency is not inferred.

Analysis rows retain source type and ID, ticker, source, UTC publication
and analysis timestamps, model/input hash, sentiment and extraction
confidence, and the source text used as evidence. `financial_analyses`
is uniquely keyed by source record and ticker, and repeated analysis
upserts those rows. Daily aggregates are grouped by ticker, exchange,
source, and UTC publication date. Social engagement weights are
logarithmic and capped at 2; records with no engagement receive weight
1, so a single viral post cannot receive unbounded influence. Raw
provider payloads and normalized source records are not modified by
analysis.

## Launch the financial intelligence dashboard

Install the project and dashboard dependencies from the repository root:

``` powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

Initialize the database and collect/analyze data before expecting
populated dashboard results:

``` powershell
.\.venv\Scripts\python.exe -m heng_seng_agent.main
.\.venv\Scripts\python.exe -m heng_seng_agent.cli ingest all
.\.venv\Scripts\python.exe -m heng_seng_agent.cli analyze all
```

These ingestion commands may contact external providers and may incur
costs depending on configuration. They are not required to launch the
dashboard against an already-populated database.

Start Streamlit from the repository root:

``` powershell
.\.venv\Scripts\python.exe -m streamlit run src/heng_seng_agent/dashboard/app.py
```

The dashboard reads the configured SQLite database (default
`data/heng_seng_agent.sqlite3`) through a read-only connection. It does
not initialize tables, make provider requests, or create chart
observations. Use the exchange, ticker, date, and source filters to
inspect persisted data. Missing tables and assets without observations
are identified as unavailable; they are not presented as zero-valued
market or sentiment observations.

Prices use provider-reported unadjusted `Close`; recent performance is
calculated from stored closes within the selected date range.
News/social/analysis date filters use UTC publication dates, while
market records use exchange-local session dates. Support, resistance,
and trading stance are displayed only with their stored source evidence.
The dashboard provides data inspection and persisted forecasts, not
investment recommendations or a freshness guarantee. Coverage and
results depend on the data already ingested and analyzed.

## Run next-session price prediction

Prediction uses only market observations and sentiment analyses already
persisted in SQLite. It does not contact yfinance, Exa, Apify, or an
external model service. The project dependency installation includes
scikit-learn for Ridge Regression and Random Forest:

``` powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m heng_seng_agent.cli predict run
```

The default run uses 60 initial training samples and 20-observation
expanding chronological validation folds. The final 20 eligible
observations are reserved as a separate chronological test holdout. At
least 20 validation and 20 final test predictions are required before a
model is eligible for selection or reported test metrics. Override the
training and minimum evaluation thresholds with `--min-training-samples`
and `--min-evaluation-samples`; both must be at least two. Use
`--db-path` to select a SQLite database.

The target is the next exchange-calendar session's simple return,
`Close[next session] / Close[current session] - 1`, and predicted price
is `last unadjusted Close * (1 + predicted return)`. Market features
include lagged 1/5/20-session returns, 5/20-session moving-average gaps,
5/20-session volatility, the one-session difference in `log1p(volume)`,
and Wilder RSI. The log-volume feature avoids the extreme percent-change
spikes caused by near-zero prior volume. The three ablations are
`market_only`, `market_social`, and `market_social_news`. Social/news
values are included only when source publication, source collection, and
persisted analysis timestamps are no later than the forecast origin.
Missing feature values are not forward-filled or replaced with invented
zeros; feature sets can therefore have different usable sample counts.

Models are a zero-next-return persistence baseline, Ridge Regression,
and a deterministic Random Forest. Ridge's `StandardScaler` is fitted
anew inside each training fold. For each asset and feature set, all
three models use the same chronological validation and final test dates.
Model/feature-set selection uses validation MAE, with validation RMSE
and stable feature/model order as tie-breakers; the final holdout does
not influence selection. Reported MAE, RMSE, R², and directional metrics
are calculated only on that final holdout. Directional accuracy is
computed only over forecasts outside a neutral band of ±0.0001 simple
return; directional coverage reports the fraction outside that band.
Thus the zero-return persistence baseline has zero directional coverage
and undefined directional accuracy, rather than being scored incorrect
on every nonzero outcome.

Evaluation records are per ticker; no pooled `ALL` row or cross-currency
raw price error average is produced. The database stores each run's
feature definitions, model parameters, data cutoff, validation-selection
scores, per-asset final-holdout metrics, and ten asset prediction
statuses. Uncertainty is not reported because no calibrated prediction
interval is implemented. Insufficient histories or missing market data
remain explicitly unavailable.

The final holdout is chronological, but historical yfinance data has no
point-in-time vintage: the source cannot reconstruct when historical
bars were first published or whether they were later revised. The
pipeline enforces event-time sentiment availability and records the
market timestamp assumption, but market-data revisions remain a
limitation on strict as-known-then backtests. Walk-forward evaluation
treats a validated daily market bar as available at its official
exchange close. Prediction quality depends on actual ingested coverage
and is not evidence of profitability. For a reproducible local check:

``` powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_prediction.py
.\.venv\Scripts\python.exe -m pytest
```

## Tests

``` powershell
python -m pytest
```

Live external integration tests are excluded from normal pytest runs and
marked with `integration`. Run them explicitly only after setting both
the opt-in flag and a valid key:

``` powershell
$env:EXA_API_KEY="..."
$env:RUN_LIVE_INTEGRATION="1"
python -m pytest tests/integration -m integration
Remove-Variable EXA_API_KEY
Remove-Variable RUN_LIVE_INTEGRATION
```
