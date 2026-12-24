from __future__ import annotations

import sqlite3
from pathlib import Path

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.database.schema import SCHEMA_SQL


def initialize_database(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")

    try:
        connection.executescript(SCHEMA_SQL)
        seed_assets(connection)
        connection.commit()
    except sqlite3.Error:
        connection.rollback()
        connection.close()
        raise
    return connection


def seed_assets(connection: sqlite3.Connection) -> int:
    before = connection.total_changes
    connection.executemany(
        """
        INSERT INTO assets (
            ticker, name, exchange, exchange_calendar, timezone,
            currency, provider_symbol, discussion_code
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            name = excluded.name,
            exchange = excluded.exchange,
            exchange_calendar = excluded.exchange_calendar,
            timezone = excluded.timezone,
            currency = excluded.currency,
            provider_symbol = excluded.provider_symbol,
            discussion_code = excluded.discussion_code
        """,
        [
            (
                asset.ticker,
                asset.name,
                asset.exchange.value,
                asset.exchange_calendar,
                asset.timezone,
                asset.currency,
                asset.provider_symbol,
                asset.discussion_code,
            )
            for asset in ASSETS
        ],
    )
    return connection.total_changes - before
