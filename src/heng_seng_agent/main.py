from __future__ import annotations

import json

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.config.settings import Settings
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.logging_config import configure_logging


def main() -> int:
    settings = Settings()
    logger = configure_logging(settings.log_level)
    logger.info(
        "Initializing application",
        extra={"app_env": settings.app_env, "database": str(settings.sqlite_db_path)},
    )

    try:
        connection = initialize_database(settings.sqlite_db_path)
        try:
            asset_count = connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        finally:
            connection.close()
    except Exception as exc:
        logger.error("Database initialization failed: %s", exc)
        return 1

    configured_assets = len(ASSETS)
    if asset_count != configured_assets:
        logger.error(
            "Asset registry/database mismatch",
            extra={"registry_assets": configured_assets, "database_assets": asset_count},
        )
        return 1

    logger.info(
        "Application foundation initialized",
        extra={
            "asset_count": asset_count,
            "database": str(settings.sqlite_db_path),
        },
    )
    print(
        json.dumps(
            {
                "status": "initialized",
                "asset_count": asset_count,
                "database": str(settings.sqlite_db_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
