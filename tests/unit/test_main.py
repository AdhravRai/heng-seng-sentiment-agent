from pathlib import Path

import pytest

from heng_seng_agent.main import main


def test_main_initializes_database(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "entrypoint.sqlite3"))

    assert main() == 0
