# Engineering Decisions

## 2026-12-24: Revised architecture

### Market and social windows

We use separate long OHLCV and short social collection windows. The 10-day social window is a design default for collection, not a backtest history guarantee.

Historical social features are unavailable unless genuine historical observations were collected. The system will mark the source unavailable and will not synthesize rows.

### Market calendars

XHKG and XKRX are the initial exchange calendars. Asia/Hong_Kong and Asia/Seoul are used for exchange-local boundaries. Persistent storage retains UTC-aware timestamps.

### Database

SQLite remains the initial implementation. There will be no speculative repository abstraction or PostgreSQL migration framework until it is needed.

### External actors

Candidate community Actors are acceptable for adapter design only after public input/output schemas are verified. Exact live compatibility and current pricing are not assumed.

The candidate identifiers are:

- LIHKG: `claude_code_reviewer/lihkg-scraper-en`
- Naver Finance: `hgservices/naver-stock-discussion-scraper`
- Telegram: `lofomachines/telegram-keyword-search-scraper` or `automation-lab/telegram-scraper`

Final actor selection requires live schema confirmation, account permissions, billing approval, and an allowed-use review.

### External credentials

`APIFY_API_TOKEN`, `EXA_API_KEY`, LLM credentials, and optional provider keys are environment variables. No key is placed in source code or logs.

### Source independence

The source orchestrator does not stop on a provider failure. Failed or unavailable providers are recorded in source status and omitted or marked unavailable for feature construction.

### Prediction cutoff

The primary cutoff is the end of the last completed exchange session. Intraday cutoffs are not assumed.

### Prediction target

The target is the next exchange-session close-to-close log return:

`log(close[t+1] / close[t])`.

### Baseline before sophistication

Persistence and zero-return baselines precede Ridge, Random Forest, and XGBoost. Persisted baselines are required comparison points for every ablation.

### Required ablation

The release evaluation requires market-only and market-plus-alternative feature comparisons. The variants use identical chronological folds and targets.

### Walk-forward

Validation and test rows are chronological. No future row, target close, or post-cutoff observation enters training.

### Claims

The system reports predictive metrics only. Profitability is not claimed without a separate, robustly evaluated trading strategy.

### Milestone 2 ingestion

yfinance is the initial OHLCV provider. Trading sessions come from exchange
calendars, not calendar-day iteration. Adjusted close remains provider data and
is not synthesized. Exa is the news provider and credentials come from
`EXA_API_KEY`. News and market provider failures remain source-specific and never
produce fake observations.
