from __future__ import annotations

import argparse
import json
from pathlib import Path

from heng_seng_agent.config.settings import Settings
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.ingestion.market import ingest_market
from heng_seng_agent.ingestion.news import ingest_news
from heng_seng_agent.logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m heng_seng_agent.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest external data")
    ingestion = ingest.add_subparsers(dest="source", required=True)
    market = ingestion.add_parser("market", help="Ingest yfinance OHLCV data")
    market.add_argument("--lookback-days", type=_positive_days, default=None)
    market.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Override SQLITE_DB_PATH",
    )
    news = ingestion.add_parser("news", help="Ingest Exa financial news")
    news.add_argument("--lookback-days", type=_positive_days, default=None)
    news.add_argument("--db-path", type=Path, default=None)
    all_sources = ingestion.add_parser("all", help="Ingest market and news")
    all_sources.add_argument("--lookback-days", type=_positive_days, default=None)
    all_sources.add_argument("--db-path", type=Path, default=None)
    return parser


def _positive_days(value: str) -> int:
    try:
        days = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("lookback days must be an integer") from exc
    if days < 1:
        raise argparse.ArgumentTypeError("lookback days must be at least 1")
    return days


def _market_summary(result) -> dict[str, object]:
    return {
        "status": result.status.value,
        "assets_attempted": result.assets_attempted,
        "assets_succeeded": result.assets_succeeded,
        "assets_failed": result.assets_failed,
        "records_collected": result.records_collected,
        "records_inserted": result.records_inserted,
        "errors": list(result.errors),
    }


def _provider_error(error: Exception) -> dict[str, object]:
    return {
        "status": "error",
        "assets_attempted": 0,
        "assets_succeeded": 0,
        "assets_failed": 0,
        "records_collected": 0,
        "records_inserted": 0,
        "errors": [str(error)],
    }


def _succeeded(summary: dict[str, object]) -> bool:
    return summary["status"] == "available" and summary["assets_failed"] == 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(settings.log_level)
    db_path = args.db_path or settings.sqlite_db_path
    lookback = (
        args.lookback_days
        if args.lookback_days is not None
        else settings.market_lookback_days
    )

    connection = initialize_database(db_path)
    try:
        if args.source == "market":
            try:
                result = _market_summary(
                    ingest_market(connection, lookback_days=lookback)
                )
            except Exception as exc:
                result = _provider_error(exc)
            print(json.dumps(result, sort_keys=True))
            return 0 if _succeeded(result) else 1

        news_lookback = (
            args.lookback_days
            if args.lookback_days is not None
            else settings.news_lookback_days
        )
        if args.source == "news":
            try:
                result = ingest_news(
                    connection,
                    lookback_days=news_lookback,
                    api_key=settings.get_secret("exa_api_key"),
                )
            except Exception as exc:
                result = _provider_error(exc)
            print(json.dumps(result, sort_keys=True))
            return 0 if _succeeded(result) else 1
        else:
            try:
                market_summary = _market_summary(
                    ingest_market(connection, lookback_days=lookback)
                )
            except Exception as exc:
                market_summary = _provider_error(exc)
            try:
                news_summary = ingest_news(
                    connection,
                    lookback_days=news_lookback,
                    api_key=settings.get_secret("exa_api_key"),
                )
            except Exception as exc:
                news_summary = _provider_error(exc)
            print(json.dumps({
                "market": market_summary,
                "news": news_summary,
            }, sort_keys=True))
            return 0 if _succeeded(market_summary) and _succeeded(news_summary) else 1
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
