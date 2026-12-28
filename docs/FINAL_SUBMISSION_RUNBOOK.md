# Final Submission Runbook

This runbook is for the already-populated local database. It
intentionally avoids ingestion commands so the final review does not
trigger API requests or actor charges.

## 1. Verify the environment and tests

From the repository root in PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Latest verified full test result for this code snapshot:
`184 passed, 1 deselected` in 12.46 seconds (Python 3.11, 28 December
2026). If the result differs, report the actual output; do not edit
tests merely to force a green run.

## 2. Initialize only if needed

The project entry point initializes SQLite and asset metadata without
collecting external data:

``` powershell
python -m heng_seng_agent.main
```

Do not run this if the local database is already initialized and the
dashboard is working.

## 3. Run analysis only on stored records (optional)

``` powershell
python -m heng_seng_agent.cli analyze all --db-path data/heng_seng_agent.sqlite3
```

This reads existing social/news records and performs analysis. If an
optional hosted LLM is configured, source text may be sent to that
provider. For a strictly local run, clear the LLM settings in the
current shell or `.env` before running analysis so the financial lexicon
fallback is used. Analysis can update persisted analysis rows, so skip
this step when preserving the audited snapshot.

## 4. Run prediction from stored data (optional)

``` powershell
python -m heng_seng_agent.cli predict run --db-path data/heng_seng_agent.sqlite3
```

This reads the local database and does not invoke market, news, or
social ingestion providers. It creates a new persisted prediction run,
so skip it when preserving the audited snapshot.

## 5. Launch the dashboard

``` powershell
python -m streamlit run src/heng_seng_agent/dashboard/app.py
```

Open the local URL printed by Streamlit. Confirm exchange and ticker
filters, market history, news/social coverage, sentiment summaries, and
latest persisted prediction statuses.

The dashboard reads the configured SQLite database through read-only
query paths. It does not collect data or create observations.

## 6. Final repository hygiene

``` powershell
git status --short
git branch --show-current
git diff --check
```

Do not commit `.env`, tokens, the virtual environment, caches, or a
local database containing private information. For any subsequent
documentation or code changes, review the complete diff and staged file
list before committing and pushing.

## 7. Explicitly avoid for the zero-spend submission

Do not run:

``` powershell
python -m heng_seng_agent.cli ingest social --allow-paid-runs
python -m heng_seng_agent.cli ingest all
```

The first explicitly authorizes Apify actor execution. The second can
invoke configured external ingestion providers. Neither is required for
the existing-data submission package.
