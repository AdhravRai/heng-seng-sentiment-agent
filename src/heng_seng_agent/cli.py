from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from heng_seng_agent.analysis import AnalysisRunResult, analyze_sentiment
from heng_seng_agent.config.settings import Settings
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.domain.models import SourceStatus
from heng_seng_agent.ingestion.market import ingest_market
from heng_seng_agent.ingestion.news import ingest_news
from heng_seng_agent.ingestion.social import ingest_social
from heng_seng_agent.logging_config import configure_logging
from heng_seng_agent.prediction.service import (
    MIN_EVALUATION_SAMPLES,
    MIN_TRAINING_SAMPLES,
    PredictionRunResult,
    run_price_prediction,
)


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
    social = ingestion.add_parser("social", help="Ingest public social posts via Apify")
    _add_social_arguments(social)
    all_sources = ingestion.add_parser("all", help="Ingest market, news and social data")
    all_sources.add_argument("--lookback-days", type=_positive_days, default=None)
    _add_social_arguments(all_sources)
    analyze = subparsers.add_parser("analyze", help="Analyze stored financial text locally")
    analysis_targets = analyze.add_subparsers(dest="analysis_target", required=True)
    for target in ("sentiment", "all"):
        target_parser = analysis_targets.add_parser(
            target,
            help="Run local sentiment and financial-intelligence analysis",
        )
        target_parser.add_argument("--db-path", type=Path, default=None)
        target_parser.add_argument(
            "--model-path",
            default=None,
            help="Local FinBERT model name or cache path (no model download is attempted)",
        )
    prediction = subparsers.add_parser(
        "predict",
        help="Evaluate and predict the next exchange trading session locally",
    )
    prediction_targets = prediction.add_subparsers(
        dest="prediction_target",
        required=True,
    )
    run_prediction = prediction_targets.add_parser(
        "run",
        help="Run walk-forward evaluation and persist next-session predictions",
    )
    run_prediction.add_argument("--db-path", type=Path, default=None)
    run_prediction.add_argument(
        "--min-training-samples",
        type=_minimum_training_samples,
        default=MIN_TRAINING_SAMPLES,
    )
    run_prediction.add_argument(
        "--min-evaluation-samples",
        type=_minimum_evaluation_samples,
        default=MIN_EVALUATION_SAMPLES,
    )
    return parser


def _add_social_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--social-lookback-days", type=_positive_days, default=None)
    parser.add_argument(
        "--max-results-per-query",
        type=_social_result_limit,
        default=None,
    )
    parser.add_argument(
        "--max-total-charge-usd",
        type=_positive_float,
        default=None,
        help="Maximum combined Apify charge across the four social actor runs",
    )
    parser.add_argument(
        "--allow-paid-runs",
        action="store_true",
        help="Explicitly allow capped paid Apify actor runs",
    )
    parser.add_argument("--db-path", type=Path, default=None)


def _positive_days(value: str) -> int:
    try:
        days = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("lookback days must be an integer") from exc
    if days < 1:
        raise argparse.ArgumentTypeError("lookback days must be at least 1")
    return days


def _positive_integer(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("sample count must be an integer") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("sample count must be at least one")
    return count


def _minimum_training_samples(value: str) -> int:
    count = _positive_integer(value)
    if count < 2:
        raise argparse.ArgumentTypeError(
            "minimum training samples must be at least two"
        )
    return count


def _minimum_evaluation_samples(value: str) -> int:
    count = _positive_integer(value)
    if count < 2:
        raise argparse.ArgumentTypeError(
            "minimum evaluation samples must be at least two"
        )
    return count


def _social_result_limit(value: str) -> int:
    try:
        results = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "results per query must be an integer"
        ) from exc
    if not 10 <= results <= 3000:
        raise argparse.ArgumentTypeError(
            "results per query must be between 10 and 3000"
        )
    return results


def _positive_float(value: str) -> float:
    try:
        amount = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("charge cap must be a number") from exc
    if not math.isfinite(amount) or amount <= 0:
        raise argparse.ArgumentTypeError("charge cap must be greater than zero")
    return amount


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


def _social_summary(result) -> dict[str, object]:
    return {
        "status": result.status.value,
        "sources_attempted": result.sources_attempted,
        "sources_succeeded": result.sources_succeeded,
        "sources_failed": result.sources_failed,
        "records_collected": result.records_collected,
        "records_inserted": result.records_inserted,
        "errors": list(result.errors),
    }


def _social_provider_error(error: Exception) -> dict[str, object]:
    return {
        "status": "error",
        "sources_attempted": 0,
        "sources_succeeded": 0,
        "sources_failed": 0,
        "records_collected": 0,
        "records_inserted": 0,
        "errors": [str(error)],
    }


def _analysis_summary(result: AnalysisRunResult) -> dict[str, object]:
    return {
        "status": result.status.value,
        "analysis_scope": result.analysis_scope,
        "model_name": result.model_name,
        "source_records_seen": result.source_records_seen,
        "analysis_rows_written": result.analysis_rows_written,
        "skipped_missing_text": result.skipped_missing_text,
        "aggregates_written": result.aggregates_written,
        "fallback_notice": result.fallback_notice,
        "errors": list(result.errors),
    }


def _prediction_summary(result: PredictionRunResult) -> dict[str, object]:
    return {
        "status": result.status.value,
        "run_id": result.run_id,
        "data_cutoff_utc": result.data_cutoff_utc.isoformat(),
        "assets_with_predictions": sum(
            prediction.predicted_next_price is not None
            for prediction in result.predictions
        ),
        "predictions": [
            prediction.model_dump(mode="json")
            for prediction in result.predictions
        ],
        "evaluations": [
            evaluation.model_dump(mode="json")
            for evaluation in result.evaluations
        ],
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
    return (
        summary["status"] == "available"
        and summary.get("assets_failed", 0) == 0
        and summary.get("sources_failed", 0) == 0
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(settings.log_level)
    db_path = args.db_path or settings.sqlite_db_path
    requested_lookback = getattr(args, "lookback_days", None)
    lookback = (
        requested_lookback
        if requested_lookback is not None
        else settings.market_lookback_days
    )

    connection = initialize_database(db_path)
    try:
        if args.command == "analyze":
            try:
                result = _analysis_summary(
                    analyze_sentiment(
                        connection,
                        model_path=(
                            args.model_path
                            or (settings.finbert_model_path.strip() or None)
                            if settings.finbert_model_path is not None
                            else args.model_path
                        ),
                        include_intelligence=args.analysis_target == "all",
                        llm_api_key=settings.get_secret("llm_api_key"),
                        llm_base_url=settings.llm_base_url,
                        llm_model=settings.llm_model,
                    )
                )
            except Exception as exc:
                result = {
                    "status": "error",
                    "errors": [str(exc)],
                }
            print(json.dumps(result, sort_keys=True))
            return 0 if result["status"] == SourceStatus.AVAILABLE.value else 1

        if args.command == "predict":
            try:
                result = _prediction_summary(
                    run_price_prediction(
                        connection,
                        min_training_samples=args.min_training_samples,
                        min_evaluation_samples=args.min_evaluation_samples,
                    )
                )
            except Exception as exc:
                result = {
                    "status": "error",
                    "errors": [str(exc)],
                }
            print(json.dumps(result, sort_keys=True))
            return 0 if result["status"] == SourceStatus.AVAILABLE.value else 1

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
            requested_lookback
            if requested_lookback is not None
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
        social_lookback = (
            args.social_lookback_days
            if args.social_lookback_days is not None
            else settings.social_collection_window_days
        )
        max_results = (
            args.max_results_per_query
            if args.max_results_per_query is not None
            else settings.social_max_results_per_query
        )
        charge_cap = (
            args.max_total_charge_usd
            if args.max_total_charge_usd is not None
            else settings.apify_max_total_charge_usd
        )
        if args.source == "social":
            try:
                result = _social_summary(
                    ingest_social(
                        connection,
                        apify_token=settings.get_secret("apify_api_token"),
                        lookback_days=social_lookback,
                        max_results_per_query=max_results,
                        max_total_charge_usd=charge_cap,
                        allow_paid_runs=args.allow_paid_runs,
                    )
                )
            except Exception as exc:
                result = _social_provider_error(exc)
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
            try:
                social_summary = _social_summary(
                    ingest_social(
                        connection,
                        apify_token=settings.get_secret("apify_api_token"),
                        lookback_days=social_lookback,
                        max_results_per_query=max_results,
                        max_total_charge_usd=charge_cap,
                        allow_paid_runs=args.allow_paid_runs,
                    )
                )
            except Exception as exc:
                social_summary = _social_provider_error(exc)
            print(json.dumps({
                "market": market_summary,
                "news": news_summary,
                "social": social_summary,
            }, sort_keys=True))
            return (
                0
                if _succeeded(market_summary)
                and _succeeded(news_summary)
                and _succeeded(social_summary)
                else 1
            )
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
