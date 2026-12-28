# Assessment Submission Status

**Project:** Heng Seng Sentiment Price Prediction Agent\
**Data snapshot date:** 28 December 2026\
**Final code verification date:** 28 December 2026\
**Verification environment:** Python 3.11, project `.venv`\
**Latest user-run full test result:** `184 passed, 1 deselected` in
12.46 seconds

## Executive summary

The repository contains an end-to-end research pipeline for market-data
ingestion, alternative-data ingestion, financial text analysis,
next-session forecasting, SQLite persistence, and an exchange-wise
Streamlit dashboard. The current local database demonstrates the
ingestion, analysis, persistence, dashboard, and market-only forecasting
paths.

The available dataset is **not sufficient to demonstrate a reliable
sentiment-enhanced forecasting result**. The implementation preserves
missing alternative-data values rather than synthesizing historical
sentiment. The submission should present this as a measured
data-coverage limitation, not claim a successful sentiment-driven
trading model.

## Existing-data snapshot

A direct row-count audit of the local SQLite database on 28 December
2026 reported:

  ----------------------------------------------------------------------------------
  Dataset / output                      Stored count Notes
  --------------------- ---------------------------- -------------------------------
  Configured assets                               10 Five HKEX and five KRX assets

  Market observations                          2,450 Historical OHLCV observations

  Social posts                                   117 Stored normalized social-post
                                                     rows; ticker/source coverage
                                                     remains uneven

  News articles                                  177 Stored news article rows

  News-to-asset                                  179 Article-to-asset associations;
  mappings                                           one article may map to multiple
                                                     assets

  Financial analysis                             346 Persisted social and news
  rows                                               analysis rows

  Daily sentiment                                236 Stored in
  aggregates                                         `sentiment_daily_aggregates`,
                                                     grouped by ticker, exchange,
                                                     source, and UTC date

  Raw provider payloads                          194 Retained provider payload rows

  Prediction runs                                 11 Persisted forecasting runs

  Price predictions                              110 Ten configured assets across
                                                     eleven runs

  Prediction                                     999 Persisted model evaluation rows
  evaluations                                        

  Source ingestion runs                           55 Recorded ingestion executions
  ----------------------------------------------------------------------------------

These are direct SQLite table row counts from the local database at the
time of the audit. They are not necessarily counts of unique external
items or unique ticker-level mentions. In particular, news-to-asset
mappings can exceed article counts because an article may be associated
with multiple assets.

The SQLite database is intentionally excluded from the source
repository. These figures describe the local assessment snapshot and
should not be interpreted as data bundled with the GitHub repository.

## Social-source coverage limitation

The current implementation configures LIHKG and public Telegram keyword
search for Hong Kong, and Naver Finance discussions and public Telegram
keyword search for South Korea. However, the stored dataset does not
satisfy the intended two-source coverage for both exchanges:

-   Hong Kong: stored social records in the audited snapshot came from
    Telegram; no LIHKG rows were present.
-   South Korea: Naver and Telegram rows were present, but coverage was
    sparse and not available for every ticker.
-   Only six of the ten configured assets had any stored social records
    in the earlier source-coverage audit; the current total row count
    does not by itself establish broader ticker coverage.

No additional actor runs were performed for this submission snapshot.
Actor configuration in code is not evidence of successful live
collection. Do not claim that every configured actor was successfully
exercised.

## Sentiment analysis

The analysis pipeline processes records already stored in SQLite. The
optional OpenAI-compatible hosted sentiment provider failed to return a
usable response during the latest observed analysis run, so remaining
records were classified with `financial-lexicon-v1`.

The lexicon is a deterministic fallback, not a trained financial
language model. Its confidence values are heuristic and should not be
presented as calibrated probabilities. Direction, stance, support, and
resistance are conservative evidence-based extractions; unsupported
levels remain unavailable.

## Forecasting and validation

The pipeline implements:

-   Next-exchange-session close-to-close simple-return prediction.
-   Market-only, market-plus-social, and market-plus-social-plus-news
    feature ablations.
-   Persistence, Ridge Regression, and deterministic Random Forest
    models.
-   Expanding chronological validation and a separate final
    chronological holdout.
-   Validation-only model selection; the final holdout is not used for
    selection.
-   Per-ticker MAE, RMSE, R-squared, and directional metrics.
-   Point-in-time availability checks for sentiment features using
    publication, collection, and analysis timestamps.

Observed results from the latest documented local prediction evaluation:

-   Market-only models had approximately 202--225 usable samples per
    asset and a 20-observation final holdout.
-   Market-only final-holdout R-squared values were negative for the
    evaluated assets, indicating that the fitted models did not
    outperform a mean-target reference on those holdouts.
-   `market_social` and `market_social_news` did not have sufficient
    usable training samples for the assets in that run because
    alternative-data history was too sparse and did not overlap
    sufficiently with market history under the point-in-time rules.

**Conclusion:** the project demonstrates a leakage-conscious forecasting
pipeline and a market-only baseline, but the available evaluation does
not establish predictive edge or a useful sentiment-enhanced forecast.
Do not describe it as profitable or as having validated sentiment alpha.

A further limitation is that historical yfinance bars do not provide
point-in-time data vintages. The backtest treats validated bars as
available at the official exchange close; later provider revisions
cannot be reconstructed.

## Dashboard

The Streamlit dashboard reads persisted SQLite records through read-only
query paths and presents exchange-, ticker-, date-, and source-filtered
market, news, social, sentiment, and forecast information. The user has
verified that the dashboard renders correctly. Dashboard values reflect
stored data and selected filters; they should not be interpreted as live
data or investment recommendations.

The dashboard's displayed totals may differ from raw table counts
because its metrics and filters can use different query scopes or
ticker-level associations. The database table counts above are the
direct row counts from the audit query.

## Reproducibility and safety

-   Latest full local test run: **184 passed, 1 deselected** in 12.46
    seconds.
-   Normal test execution does not require live credentials; live
    integration tests are separately marked and opt-in.
-   Social actor execution requires explicit `--allow-paid-runs`
    authorization.
-   No additional API spending or actor runs were performed for this
    submission snapshot.
-   `.env`, API keys, local virtual environments, SQLite database files,
    and machine-specific caches must not be committed or included in a
    public source archive.

## Requirement coverage statement

  -----------------------------------------------------------------------
  Assessment area                     Status in this snapshot
  ----------------------------------- -----------------------------------
  Market-data ingestion for ten       Implemented; stored market history
  assets                              available

  Exa news ingestion                  Implemented; 177 articles in the
                                      audited local database

  Social ingestion adapters           Implemented for LIHKG, Naver, and
                                      Telegram

  Two social sources per exchange in  **Not met**: HK has Telegram only;
  stored data                         KR coverage is sparse

  UTC timestamp normalization and     Implemented in
  provenance                          ingestion/normalization layer

  Sentiment and financial             Implemented; local lexicon fallback
  intelligence extraction             used in the latest observed run

  Exchange-wise dashboard             Implemented and locally verified by
                                      user

  Next-session price prediction       Implemented; market-only feature
                                      set available

  Sentiment-enhanced next-session     **Insufficient historical overlap**
  prediction                          in the latest documented evaluation

  Out-of-sample evaluation            Chronological validation and final
                                      holdout implemented; current
                                      market-only performance is weak

  Automated test suite                **184 passed, 1 deselected** in the
                                      latest user-run full test
  -----------------------------------------------------------------------

## Recommended presentation

Present the project as a functioning research pipeline with explicit
data provenance, leakage controls, chronological evaluation, and a
dashboard. Be direct about incomplete Hong Kong social-source coverage
and insufficient historical alternative-data overlap. The most
defensible engineering result is the end-to-end system and its
evaluation discipline---not a claim of successful sentiment-based price
prediction.
