# Implementation Milestones

Implementation starts only after this design is reviewed and external integration prerequisites are confirmed.

## Milestone 0: Project foundation

Exit criteria:

- Python project and test configuration are created.
- `.env.example` is complete and `.env` is ignored.
- Pydantic schemas validate asset, source observation, and timestamp types.
- Market, social, and news source statuses are defined.
- No credentials or tokens exist in source control.

## Milestone 1: Database and immutable ingestion

Exit criteria:

- SQLite schema is created and migration-free.
- Raw payload storage is append-only.
- Market data ingestion is tested with mocked data.
- Source collection metadata and provenance are persisted.

## Milestone 2: News ingestion

Exit criteria:

- Exa adapter uses environment credentials.
- UTC publication timestamps are normalized and validated.
- De-duplication and relevance filtering are tested.
- Articles after a cutoff are excluded.

## Milestone 3: Social adapters

Exit criteria:

- LIHKG candidate adapter schema is verified with a non-production or approved live run.
- Naver candidate adapter schema is verified with an approved live run.
- Telegram candidate is selected and schema-verified.
- Each adapter is independently enabled or disabled.
- A source failure does not stop other adapters.
- At least two usable sources are integrated or their access limitations are documented.

## Milestone 4: Sentiment and extraction

Exit criteria:

- FinBERT tests cover representative text.
- LLM extraction uses Pydantic validation.
- Null values are used for unsupported levels and positions.
- LLM fallback behavior is deterministic and logged.

## Milestone 5: Temporal features

Exit criteria:

- Exchange calendars are used for XHKG and XKRX.
- Market, social, and news windows are separate.
- As-of joins exclude future observations.
- Leakage and target-alignment tests pass.
- Missing/social-unavailable states are explicit.

## Milestone 6: Persistence and simple baselines

Exit criteria:

- Persistence baseline is saved and evaluated.
- Zero-return baseline is saved and evaluated.
- Ridge market baseline is saved and evaluated.
- Metrics include MAE, RMSE, R², directional accuracy, and test period.

## Milestone 7: Walk-forward evaluation and ablation

Exit criteria:

- Chronological folds use exchange calendars.
- `market_only`, `market_social`, `market_news`, and `market_social_news` use identical folds.
- Alternative-feature availability is enforced.
- Residual and prediction-vs-actual outputs are generated.
- No profitability claim is made.

## Milestone 8: API

Exit criteria:

- Health, assets, sentiment, news, prediction, and exchange-report endpoints pass tests.
- API schemas validate responses.
- Source status is exposed without credentials.

## Milestone 9: Dashboard

Exit criteria:

- Exchange and ticker selection work.
- Source freshness and data availability are visible.
- Forecast and actual values are visually separated.
- Support/resistance and recent news are shown only when supported by records.

## Milestone 10: Reproducibility and audit

Exit criteria:

- Setup, training, live collection, actor configuration, and test commands are documented.
- Integration tests are credential-gated.
- README and model report match implemented behavior.
- Complete repository audit passes.
