from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Callable
from uuid import uuid4

import numpy as np
import pandas as pd

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.domain.models import (
    Asset,
    PredictionEvaluation,
    PredictionEvaluationStatus,
    PricePrediction,
    PricePredictionStatus,
    SourceStatus,
)
from heng_seng_agent.prediction.evaluation import (
    MODEL_NAMES,
    MODEL_PARAMETERS,
    RANDOM_SEED,
    WalkForwardResult,
    classify_return_direction,
    evaluate_walk_forward,
    fit_model_predict,
)
from heng_seng_agent.prediction.features import (
    FEATURE_DEFINITIONS,
    FEATURE_SETS,
    TARGET_COLUMN,
    build_asset_feature_frame,
    latest_features_as_of,
    next_exchange_session,
)


METHOD_VERSION = "next-session-return-v2"
MIN_TRAINING_SAMPLES = 60
MIN_EVALUATION_SAMPLES = 20
WALK_FORWARD_TEST_SIZE = 20

MARKET_INPUT_COLUMNS = (
    "ticker",
    "source",
    "session_date",
    "session_close_utc",
    "retrieved_at_utc",
    "close",
    "volume",
)
SOCIAL_INPUT_COLUMNS = (
    "source_id",
    "ticker",
    "published_at_utc",
    "collected_at_utc",
)
ANALYSIS_INPUT_COLUMNS = (
    "record_type",
    "source_id",
    "ticker",
    "published_at_utc",
    "source_published_at_utc",
    "source_collected_at_utc",
    "analyzed_at_utc",
    "sentiment_score",
    "views",
    "likes",
    "comments",
    "reposts",
    "relevance_score",
)


@dataclass(frozen=True)
class PredictionRunResult:
    status: SourceStatus
    run_id: str
    created_at_utc: datetime
    data_cutoff_utc: datetime
    predictions: tuple[PricePrediction, ...]
    evaluations: tuple[PredictionEvaluation, ...]


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Prediction clock must return a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row["name"]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def _read_inputs(
    connection: sqlite3.Connection,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tables = _table_names(connection)
    tickers = tuple(asset.ticker for asset in ASSETS)
    ticker_placeholders = ", ".join("?" for _ in tickers)

    market_rows = (
        pd.read_sql_query(
            f"""
            SELECT ticker, source, session_date, session_close_utc,
                retrieved_at_utc, close, volume
            FROM market_observations
            WHERE ticker IN ({ticker_placeholders}) AND source = 'yfinance'
            ORDER BY ticker, session_date
            """,
            connection,
            params=tickers,
        )
        if "market_observations" in tables
        else pd.DataFrame(columns=MARKET_INPUT_COLUMNS)
    )
    social_posts = (
        pd.read_sql_query(
            f"""
            SELECT post_id AS source_id, ticker, published_at_utc, collected_at_utc
            FROM social_posts
            WHERE ticker IN ({ticker_placeholders})
            """,
            connection,
            params=tickers,
        )
        if "social_posts" in tables
        else pd.DataFrame(columns=SOCIAL_INPUT_COLUMNS)
    )
    if "financial_analyses" not in tables:
        return (
            market_rows,
            social_posts,
            pd.DataFrame(columns=ANALYSIS_INPUT_COLUMNS),
        )

    social_join = (
        """
        LEFT JOIN social_posts AS social
            ON analysis.record_type = 'social'
            AND social.post_id = analysis.source_id
        """
        if "social_posts" in tables
        else ""
    )
    news_join = (
        """
        LEFT JOIN news_articles AS news
            ON analysis.record_type = 'news'
            AND news.article_id = analysis.source_id
        """
        if "news_articles" in tables
        else ""
    )
    social_published = (
        "social.published_at_utc" if "social_posts" in tables else "NULL"
    )
    social_collected = (
        "social.collected_at_utc" if "social_posts" in tables else "NULL"
    )
    news_published = (
        "news.published_at_utc" if "news_articles" in tables else "NULL"
    )
    news_collected = (
        "news.collected_at_utc" if "news_articles" in tables else "NULL"
    )
    social_engagement = (
        "social.views, social.likes, social.comments, social.reposts"
        if "social_posts" in tables
        else "NULL AS views, NULL AS likes, NULL AS comments, NULL AS reposts"
    )
    news_relevance = (
        "news.relevance_score" if "news_articles" in tables else "NULL"
    )
    analyses = pd.read_sql_query(
        f"""
        SELECT analysis.record_type, analysis.source_id, analysis.ticker,
            analysis.published_at_utc,
            COALESCE({social_published}, {news_published})
                AS source_published_at_utc,
            COALESCE({social_collected}, {news_collected})
                AS source_collected_at_utc,
            analysis.analyzed_at_utc, analysis.sentiment_score,
            {social_engagement}, {news_relevance} AS relevance_score
        FROM financial_analyses AS analysis
        {social_join}
        {news_join}
        WHERE analysis.ticker IN ({ticker_placeholders})
        """,
        connection,
        params=tickers,
    ).reindex(columns=ANALYSIS_INPUT_COLUMNS)
    return market_rows, social_posts, analyses


def _empty_evaluation(
    *,
    run_id: str,
    ticker: str,
    feature_set: str,
    model_name: str,
    result: WalkForwardResult,
) -> PredictionEvaluation:
    return PredictionEvaluation(
        run_id=run_id,
        ticker=ticker,
        feature_set=feature_set,
        model_name=model_name,
        status=result.status,
        available_samples=result.available_samples,
        evaluation_samples=result.evaluation_samples,
        mae=result.mae,
        rmse=result.rmse,
        r2=result.r2,
        directional_accuracy=result.directional_accuracy,
        directional_coverage=result.directional_coverage,
        selection_samples=result.selection_samples,
        selection_mae=result.selection_mae,
        selection_rmse=result.selection_rmse,
    )


def price_from_return(last_price: float, predicted_return: float) -> float:
    if not math.isfinite(last_price) or last_price <= 0:
        raise ValueError("Last observed price must be finite and positive")
    if not math.isfinite(predicted_return) or predicted_return <= -1.0:
        raise ValueError("Predicted simple return must be finite and greater than -100%")
    predicted_price = last_price * (1.0 + predicted_return)
    if not math.isfinite(predicted_price) or predicted_price <= 0:
        raise ValueError("Predicted next-session price must be finite and positive")
    return predicted_price


def _eligible_training_rows(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> pd.DataFrame:
    eligible = frame.dropna(subset=[*feature_names, TARGET_COLUMN]).copy()
    numeric = eligible.loc[:, [*feature_names, TARGET_COLUMN]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    finite = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    return eligible.loc[finite].sort_values("session_date").reset_index(drop=True)


def _prediction_for_asset(
    *,
    run_id: str,
    asset: Asset,
    frame: pd.DataFrame,
    social_posts: pd.DataFrame,
    analyses: pd.DataFrame,
    evaluations: dict[tuple[str, str], PredictionEvaluation],
    cutoff: datetime,
    min_training_samples: int,
) -> PricePrediction:
    if frame.empty:
        return PricePrediction(
            run_id=run_id,
            ticker=asset.ticker,
            status=PricePredictionStatus.MISSING_MARKET_DATA,
            prediction_timestamp_utc=cutoff,
            data_cutoff_timestamp_utc=cutoff,
            message="No valid completed yfinance observations are stored for this asset.",
        )

    last_row = latest_features_as_of(
        asset,
        frame,
        social_posts,
        analyses,
        cutoff_utc=cutoff,
    )
    if last_row is None:
        raise ValueError(f"Latest market feature row is unavailable for {asset.ticker}")
    last_session_date = last_row["session_date"]
    next_session_date = next_exchange_session(asset, last_session_date)
    last_price = float(last_row["close"])
    if next_session_date is None:
        return PricePrediction(
            run_id=run_id,
            ticker=asset.ticker,
            status=PricePredictionStatus.CALENDAR_UNAVAILABLE,
            last_session_date=last_session_date,
            last_observed_price=last_price,
            prediction_timestamp_utc=cutoff,
            data_cutoff_timestamp_utc=cutoff,
            message="The exchange calendar has no next session in its supported range.",
        )

    feature_order = tuple(FEATURE_SETS)
    model_order = MODEL_NAMES
    candidates = [
        evaluation
        for evaluation in evaluations.values()
        if evaluation.ticker == asset.ticker
        and evaluation.status == PredictionEvaluationStatus.AVAILABLE
        and evaluation.selection_mae is not None
    ]
    candidates.sort(
        key=lambda item: (
            item.selection_mae if item.selection_mae is not None else math.inf,
            item.selection_rmse if item.selection_rmse is not None else math.inf,
            feature_order.index(item.feature_set),
            model_order.index(item.model_name),
        )
    )

    selected: PredictionEvaluation | None = None
    predicted_return: float | None = None
    invalid_outputs = 0
    for candidate in candidates:
        features = FEATURE_SETS[candidate.feature_set]
        training_rows = _eligible_training_rows(frame, features)
        if len(training_rows) < min_training_samples:
            continue
        if candidate.model_name != "persistence":
            latest_values = last_row.loc[list(features)].to_numpy(dtype=float)
            if not np.isfinite(latest_values).all():
                continue
        candidate_return = fit_model_predict(
            candidate.model_name,
            training_rows,
            features,
            last_row,
        )
        if candidate_return <= -1.0:
            invalid_outputs += 1
            continue
        selected = candidate
        predicted_return = candidate_return
        break

    status = PricePredictionStatus.AVAILABLE
    message = None
    if selected is None:
        status = PricePredictionStatus.BASELINE_ONLY_INSUFFICIENT_HISTORY
        selected = evaluations.get((asset.ticker, "market_only", "persistence"))
        predicted_return = 0.0
        message = (
            "No model had both sufficient validation history and an untouched "
            "chronological test window with current features; the zero-return "
            "persistence baseline is shown without test metrics."
        )
        if invalid_outputs:
            message += f" {invalid_outputs} model output(s) below -100% were rejected."
    elif selected.model_name == "persistence":
            message = (
                "The zero-return persistence baseline achieved the lowest validation "
                "MAE among eligible candidates. The forecast carries forward the last "
                "observed close; it does not indicate a bullish or bearish signal."
            )

    if predicted_return is None:
        raise ValueError(f"No return prediction was produced for {asset.ticker}")
    try:
        predicted_price = price_from_return(last_price, predicted_return)
    except ValueError as exc:
        return PricePrediction(
            run_id=run_id,
            ticker=asset.ticker,
            status=PricePredictionStatus.INVALID_MODEL_OUTPUT,
            last_session_date=last_session_date,
            prediction_session_date=next_session_date,
            last_observed_price=last_price,
            prediction_timestamp_utc=cutoff,
            data_cutoff_timestamp_utc=cutoff,
            message=str(exc),
        )

    return PricePrediction(
        run_id=run_id,
        ticker=asset.ticker,
        status=status,
        last_session_date=last_session_date,
        prediction_session_date=next_session_date,
        last_observed_price=last_price,
        predicted_return=predicted_return,
        predicted_next_price=predicted_price,
        predicted_direction=classify_return_direction(predicted_return),
        model_used=selected.model_name if selected is not None else "persistence",
        feature_set=selected.feature_set if selected is not None else "market_only",
        prediction_timestamp_utc=cutoff,
        data_cutoff_timestamp_utc=cutoff,
        evaluation_mae=selected.mae if selected is not None else None,
        evaluation_rmse=selected.rmse if selected is not None else None,
        evaluation_r2=selected.r2 if selected is not None else None,
        evaluation_directional_accuracy=(
            selected.directional_accuracy if selected is not None else None
        ),
        evaluation_directional_coverage=(
            selected.directional_coverage if selected is not None else None
        ),
        evaluation_samples=selected.evaluation_samples if selected is not None else 0,
        message=message,
    )


def _metadata(
    *,
    cutoff: datetime,
    feature_counts: dict[str, int],
    rejected_market_rows: dict[str, int],
    min_training_samples: int,
    min_evaluation_samples: int,
) -> dict[str, object]:
    return {
        "method_version": METHOD_VERSION,
        "price_basis": "unadjusted yfinance Close",
        "target": "next exchange-calendar session Close / current Close - 1",
        "target_units": "decimal simple return; e.g. 0.01 means +1%",
        "historical_market_timestamp_assumption": (
            "A validated daily market bar is treated as available at its official "
            "exchange close; point-in-time yfinance revisions are unavailable."
        ),
        "sentiment_availability_rule": (
            "Source publication, source collection, and persisted analysis timestamps "
            "must all be no later than the prediction cutoff."
        ),
        "data_cutoff_utc": cutoff.isoformat(),
        "feature_sets": {
            name: list(features) for name, features in FEATURE_SETS.items()
        },
        "feature_definitions": FEATURE_DEFINITIONS,
        "sentiment_lookback_calendar_days": 10,
        "missing_feature_policy": (
            "No forward fill or zero imputation; each feature set uses complete "
            "observations only."
        ),
        "evaluation_protocol": {
            "type": "expanding chronological validation plus final holdout",
            "initial_training_samples": min_training_samples,
            "validation_window_samples": WALK_FORWARD_TEST_SIZE,
            "final_holdout_samples": WALK_FORWARD_TEST_SIZE,
            "minimum_samples_per_validation_and_holdout": min_evaluation_samples,
            "random_train_test_split": False,
            "selection_uses_final_holdout": False,
        },
        "directional_metrics": {
            "neutral_band_decimal_return": 0.0001,
            "coverage": "fraction of final-holdout predictions outside the neutral band",
            "accuracy": (
                "fraction directionally correct among predictions outside the "
                "neutral band; null if coverage is zero"
            ),
        },
        "models": {
            name: MODEL_PARAMETERS[name]
            for name in MODEL_NAMES
        },
        "forecast_model_selection": (
            "For each asset, select the eligible evaluated model/feature-set with "
            "lowest validation MAE; ties use validation RMSE, feature-set order, "
            "then model order. The final chronological holdout is reserved for "
            "reported test metrics and is not used for selection."
        ),
        "random_seed": RANDOM_SEED,
        "scikit_learn_version": version("scikit-learn"),
        "market_session_counts": feature_counts,
        "rejected_market_observation_counts": rejected_market_rows,
        "uncertainty": "not estimated",
        "prediction_timestamp_semantics": (
            "Current UTC time after source reads; historical evaluation origins use "
            "the official exchange session close."
        ),
    }


def _persist_run(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    cutoff: datetime,
    metadata: dict[str, object],
    evaluations: tuple[PredictionEvaluation, ...],
    predictions: tuple[PricePrediction, ...],
) -> None:
    with connection:
        connection.execute(
            """
            INSERT INTO prediction_runs (
                run_id, created_at_utc, data_cutoff_utc, method_version, metadata_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                cutoff.isoformat(timespec="microseconds"),
                cutoff.isoformat(timespec="microseconds"),
                METHOD_VERSION,
                json.dumps(metadata, sort_keys=True, ensure_ascii=True),
            ),
        )
        connection.executemany(
            """
            INSERT INTO prediction_evaluations (
                run_id, ticker, feature_set, model_name, status,
                available_samples, evaluation_samples, mae, rmse, r2,
                directional_accuracy, directional_coverage, selection_samples,
                selection_mae, selection_rmse, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item.run_id,
                    item.ticker,
                    item.feature_set,
                    item.model_name,
                    item.status.value,
                    item.available_samples,
                    item.evaluation_samples,
                    item.mae,
                    item.rmse,
                    item.r2,
                    item.directional_accuracy,
                    item.directional_coverage,
                    item.selection_samples,
                    item.selection_mae,
                    item.selection_rmse,
                    item.error_message,
                )
                for item in evaluations
            ],
        )
        connection.executemany(
            """
            INSERT INTO price_predictions (
                run_id, ticker, status, last_session_date,
                prediction_session_date, last_observed_price, predicted_return,
                predicted_next_price, predicted_direction, model_used,
                feature_set, prediction_timestamp_utc, data_cutoff_utc,
                evaluation_mae, evaluation_rmse, evaluation_r2,
                evaluation_directional_accuracy, evaluation_directional_coverage,
                evaluation_samples, message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item.run_id,
                    item.ticker,
                    item.status.value,
                    item.last_session_date.isoformat()
                    if item.last_session_date
                    else None,
                    item.prediction_session_date.isoformat()
                    if item.prediction_session_date
                    else None,
                    item.last_observed_price,
                    item.predicted_return,
                    item.predicted_next_price,
                    item.predicted_direction.value
                    if item.predicted_direction
                    else None,
                    item.model_used,
                    item.feature_set,
                    item.prediction_timestamp_utc.isoformat(timespec="microseconds"),
                    item.data_cutoff_timestamp_utc.isoformat(timespec="microseconds"),
                    item.evaluation_mae,
                    item.evaluation_rmse,
                    item.evaluation_r2,
                    item.evaluation_directional_accuracy,
                    item.evaluation_directional_coverage,
                    item.evaluation_samples,
                    item.message,
                )
                for item in predictions
            ],
        )


def run_price_prediction(
    connection: sqlite3.Connection,
    *,
    clock: Callable[[], datetime] | None = None,
    min_training_samples: int = MIN_TRAINING_SAMPLES,
    min_evaluation_samples: int = MIN_EVALUATION_SAMPLES,
) -> PredictionRunResult:
    if min_training_samples < 2:
        raise ValueError("min_training_samples must be at least two")
    if min_evaluation_samples < 2:
        raise ValueError("min_evaluation_samples must be at least two")
    clock = clock or (lambda: datetime.now(timezone.utc))
    market_rows, social_posts, analyses = _read_inputs(connection)
    cutoff = _utc(clock())
    run_id = str(uuid4())

    feature_frames: dict[str, pd.DataFrame] = {}
    rejected_market_rows: dict[str, int] = {}
    evaluations_by_asset: dict[
        str, dict[tuple[str, str], PredictionEvaluation]
    ] = {}
    available_counts: dict[str, int] = {}
    evaluations: list[PredictionEvaluation] = []

    for asset in ASSETS:
        feature_result = build_asset_feature_frame(
            asset,
            market_rows,
            social_posts,
            analyses,
            data_cutoff_utc=cutoff,
        )
        frame = feature_result.frame
        feature_frames[asset.ticker] = frame
        rejected_market_rows[asset.ticker] = feature_result.rejected_market_rows
        available_counts[asset.ticker] = (
            int(frame["close"].notna().sum()) if not frame.empty else 0
        )
        asset_evaluations: dict[tuple[str, str], PredictionEvaluation] = {}
        for feature_set, features in FEATURE_SETS.items():
            for model_name in MODEL_NAMES:
                result = evaluate_walk_forward(
                    frame,
                    features,
                    model_name,
                    initial_train_size=min_training_samples,
                    test_size=WALK_FORWARD_TEST_SIZE,
                    minimum_evaluation_samples=min_evaluation_samples,
                )
                evaluation = _empty_evaluation(
                    run_id=run_id,
                    ticker=asset.ticker,
                    feature_set=feature_set,
                    model_name=model_name,
                    result=result,
                )
                asset_evaluations[(feature_set, model_name)] = evaluation
                evaluations.append(evaluation)
        evaluations_by_asset[asset.ticker] = asset_evaluations

    predictions = tuple(
        _prediction_for_asset(
            run_id=run_id,
            asset=asset,
            frame=feature_frames[asset.ticker],
            social_posts=social_posts,
            analyses=analyses,
            evaluations=evaluations_by_asset[asset.ticker],
            cutoff=cutoff,
            min_training_samples=min_training_samples,
        )
        for asset in ASSETS
    )
    metadata = _metadata(
        cutoff=cutoff,
        feature_counts=available_counts,
        rejected_market_rows=rejected_market_rows,
        min_training_samples=min_training_samples,
        min_evaluation_samples=min_evaluation_samples,
    )
    evaluation_tuple = tuple(evaluations)
    _persist_run(
        connection,
        run_id=run_id,
        cutoff=cutoff,
        metadata=metadata,
        evaluations=evaluation_tuple,
        predictions=predictions,
    )

    predicted_count = sum(
        prediction.predicted_next_price is not None
        for prediction in predictions
    )
    if predicted_count == 0:
        status = (
            SourceStatus.NOT_COLLECTED
            if all(
                item.status == PricePredictionStatus.MISSING_MARKET_DATA
                for item in predictions
            )
            else SourceStatus.ERROR
        )
    elif predicted_count < len(ASSETS):
        status = SourceStatus.PARTIAL
    else:
        status = SourceStatus.AVAILABLE
    return PredictionRunResult(
        status=status,
        run_id=run_id,
        created_at_utc=cutoff,
        data_cutoff_utc=cutoff,
        predictions=predictions,
        evaluations=evaluation_tuple,
    )
