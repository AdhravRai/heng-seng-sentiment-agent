from pathlib import Path

from heng_seng_agent.database.connection import initialize_database


def test_database_initializes_schema_and_assets(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "foundation.sqlite3")
    try:
        asset_count = connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

        assert asset_count == 10
        assert {
            "assets",
            "source_runs",
            "raw_payloads",
            "social_posts",
            "news_articles",
        }.issubset(tables)
    finally:
        connection.close()


def test_database_enforces_foreign_keys(tmp_path: Path) -> None:
    connection = initialize_database(tmp_path / "foreign-keys.sqlite3")
    try:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        connection.close()
