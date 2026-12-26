from pathlib import Path

import pytest
from pydantic import ValidationError

from heng_seng_agent.config.settings import Settings


def test_settings_loads_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setenv("SOCIAL_COLLECTION_WINDOW_DAYS", "14")
    monkeypatch.setenv("SOCIAL_MAX_RESULTS_PER_QUERY", "20")
    monkeypatch.setenv("APIFY_MAX_TOTAL_CHARGE_USD", "0.5")
    monkeypatch.setenv("APIFY_API_TOKEN", "test-token")
    monkeypatch.setenv("FINBERT_MODEL_PATH", "local/finbert")

    settings = Settings(_env_file=None)

    assert settings.app_env == "test"
    assert settings.log_level == "DEBUG"
    assert settings.sqlite_db_path == tmp_path / "test.sqlite3"
    assert settings.social_collection_window_days == 14
    assert settings.social_max_results_per_query == 20
    assert settings.apify_max_total_charge_usd == 0.5
    assert settings.finbert_model_path == "local/finbert"
    assert settings.get_secret("apify_api_token") == "test-token"
    assert "test-token" not in repr(settings)


def test_settings_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "NOPE")
    monkeypatch.setenv("SOCIAL_COLLECTION_WINDOW_DAYS", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
