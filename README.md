# Heng Seng Sentiment Price Prediction Agent

This repository currently implements Milestone 1: project foundation.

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

## Tests

```powershell
python -m pytest
```
