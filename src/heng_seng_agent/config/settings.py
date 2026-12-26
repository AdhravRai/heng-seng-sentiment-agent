from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded only from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
    )

    app_env: str = Field(default="development", min_length=1)
    log_level: str = Field(default="INFO", pattern=r"(?i)^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    sqlite_db_path: Path = Field(default=Path("data/heng_seng_agent.sqlite3"))
    social_collection_window_days: int = Field(default=10, ge=1, le=90)
    market_lookback_days: int = Field(default=365, ge=1, le=3650)
    news_lookback_days: int = Field(default=30, ge=1, le=365)
    finbert_model_path: str | None = None
    social_max_results_per_query: int = Field(default=10, ge=10, le=3000)
    apify_max_total_charge_usd: float = Field(default=1.0, gt=0)

    apify_api_token: SecretStr | None = None
    exa_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None

    def get_secret(self, name: str) -> str | None:
        value = getattr(self, name)

        if value is None:
            return None

        if hasattr(value, "get_secret_value"):
            value = value.get_secret_value()

        if isinstance(value, str):
            return value.strip() or None

        return str(value)
