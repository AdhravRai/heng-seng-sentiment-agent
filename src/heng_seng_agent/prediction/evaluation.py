from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from heng_seng_agent.domain.models import (
    MarketDirection,
    PredictionEvaluationStatus,
)
from heng_seng_agent.prediction.features import (
    PREDICTION_TIMESTAMP_COLUMN,
    TARGET_COLUMN,
    TARGET_SESSION_COLUMN,
)


RANDOM_SEED = 42
DIRECTION_NEUTRAL_BAND = 0.0001
MODEL_NAMES = ("persistence", "ridge", "random_forest")
MODEL_PARAMETERS = {
    "persistence": {"prediction": "zero next-session return"},
    "ridge": {"scaler": "StandardScaler", "alpha": 1.0},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_leaf": 3,
        "random_state": RANDOM_SEED,
        "n_jobs": 1,
    },
}


@dataclass(frozen=True)
class WalkForwardResult:
    status: PredictionEvaluationStatus
    available_samples: int
    evaluation_samples: int
    predictions: pd.DataFrame
    mae: float | None
    rmse: float | None
    r2: float | None
    directional_accuracy: float | None
    directional_coverage: float | None
    selection_samples: int
    selection_mae: float | None
    selection_rmse: float | None


def chronological_walk_forward_splits(
    sample_count: int,
    *,
    initial_train_size: int,
    test_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if initial_train_size < 1:
        raise ValueError("initial_train_size must be at least one")
    if test_size < 1:
        raise ValueError("test_size must be at least one")
    for test_start in range(initial_train_size, sample_count, test_size):
        train_indices = np.arange(0, test_start, dtype=int)
        test_indices = np.arange(
            test_start,
            min(test_start + test_size, sample_count),
            dtype=int,
        )
        if len(test_indices):
            yield train_indices, test_indices


def calculate_return_metrics(
    actual: list[float] | np.ndarray,
    predicted: list[float] | np.ndarray,
    *,
    minimum_samples: int = 1,
) -> dict[str, float | None]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if (
        len(actual_values) != len(predicted_values)
        or not np.isfinite(actual_values).all()
        or not np.isfinite(predicted_values).all()
    ):
        raise ValueError("Metric inputs must be equal-length finite values")
    if len(actual_values) < minimum_samples:
        return {
            "mae": None,
            "rmse": None,
            "r2": None,
            "directional_accuracy": None,
            "directional_coverage": None,
        }
    errors = predicted_values - actual_values
    mae = float(np.mean(np.abs(errors)))
    rmse = float(math.sqrt(np.mean(np.square(errors))))
    total_variance = float(np.sum(np.square(actual_values - np.mean(actual_values))))
    r2 = (
        float(1.0 - np.sum(np.square(errors)) / total_variance)
        if len(actual_values) >= 2 and total_variance > 0
        else None
    )
    actual_directions = _direction_signs(actual_values)
    predicted_directions = _direction_signs(predicted_values)
    directional_mask = predicted_directions != 0
    directional_coverage = float(np.mean(directional_mask))
    directional_accuracy = (
        float(
            np.mean(
                actual_directions[directional_mask]
                == predicted_directions[directional_mask]
            )
        )
        if directional_mask.any()
        else None
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "directional_accuracy": directional_accuracy,
        "directional_coverage": directional_coverage,
    }


def _direction_signs(values: np.ndarray) -> np.ndarray:
    return np.where(
        values > DIRECTION_NEUTRAL_BAND,
        1,
        np.where(values < -DIRECTION_NEUTRAL_BAND, -1, 0),
    )


def classify_return_direction(value: float) -> MarketDirection:
    if value > DIRECTION_NEUTRAL_BAND:
        return MarketDirection.BULLISH
    if value < -DIRECTION_NEUTRAL_BAND:
        return MarketDirection.BEARISH
    return MarketDirection.NEUTRAL


def make_regressor(
    model_name: str,
) -> Pipeline | RandomForestRegressor | None:
    if model_name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=MODEL_PARAMETERS["random_forest"]["n_estimators"],
            max_depth=MODEL_PARAMETERS["random_forest"]["max_depth"],
            min_samples_leaf=MODEL_PARAMETERS["random_forest"]["min_samples_leaf"],
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if model_name != "persistence":
        raise ValueError(f"Unsupported prediction model: {model_name}")
    return None


def fit_model_predict(
    model_name: str,
    training_rows: pd.DataFrame,
    feature_names: tuple[str, ...],
    prediction_row: pd.Series,
) -> float:
    if model_name == "persistence":
        return 0.0
    model = make_regressor(model_name)
    if model is None:
        raise ValueError(f"No estimator is available for {model_name}")
    values = prediction_row.loc[list(feature_names)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Latest feature vector contains missing or non-finite values")
    model.fit(
        training_rows.loc[:, list(feature_names)].to_numpy(dtype=float),
        training_rows[TARGET_COLUMN].to_numpy(dtype=float),
    )
    predicted = float(model.predict(values.reshape(1, -1))[0])
    if not math.isfinite(predicted):
        raise ValueError(f"{model_name} produced a non-finite prediction")
    return predicted


def evaluate_walk_forward(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    model_name: str,
    *,
    initial_train_size: int = 60,
    test_size: int = 20,
    minimum_evaluation_samples: int = 20,
) -> WalkForwardResult:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported prediction model: {model_name}")
    if minimum_evaluation_samples < 1:
        raise ValueError("minimum_evaluation_samples must be at least one")
    required = (*feature_names, TARGET_COLUMN)
    eligible = frame.dropna(subset=list(required)).copy()
    if eligible.empty:
        return WalkForwardResult(
            status=PredictionEvaluationStatus.INSUFFICIENT_TRAINING,
            available_samples=0,
            evaluation_samples=0,
            predictions=_empty_predictions(),
            mae=None,
            rmse=None,
            r2=None,
            directional_accuracy=None,
            directional_coverage=None,
            selection_samples=0,
            selection_mae=None,
            selection_rmse=None,
        )

    numeric = eligible.loc[:, list(required)].apply(pd.to_numeric, errors="coerce")
    finite_rows = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    eligible = eligible.loc[finite_rows].sort_values("session_date").reset_index(drop=True)
    available_samples = len(eligible)
    if available_samples <= initial_train_size:
        return WalkForwardResult(
            status=PredictionEvaluationStatus.INSUFFICIENT_TRAINING,
            available_samples=available_samples,
            evaluation_samples=0,
            predictions=_empty_predictions(),
            mae=None,
            rmse=None,
            r2=None,
            directional_accuracy=None,
            directional_coverage=None,
            selection_samples=0,
            selection_mae=None,
            selection_rmse=None,
        )

    holdout_start = max(initial_train_size, available_samples - test_size)
    validation_predictions: list[dict[str, object]] = []
    for training_indices, test_indices in chronological_walk_forward_splits(
        holdout_start,
        initial_train_size=initial_train_size,
        test_size=test_size,
    ):
        training = eligible.iloc[training_indices]
        testing = eligible.iloc[test_indices]
        if (
            not training.empty
            and training[TARGET_SESSION_COLUMN].max()
            > testing["session_date"].min()
        ):
            raise ValueError("Walk-forward training labels extend beyond the test cutoff")

        if model_name == "persistence":
            predicted_values = np.zeros(len(testing), dtype=float)
        else:
            estimator = make_regressor(model_name)
            if estimator is None:
                raise ValueError(f"No estimator is available for {model_name}")
            estimator.fit(
                training.loc[:, list(feature_names)].to_numpy(dtype=float),
                training[TARGET_COLUMN].to_numpy(dtype=float),
            )
            predicted_values = estimator.predict(
                testing.loc[:, list(feature_names)].to_numpy(dtype=float)
            )
        for (_, row), predicted_value in zip(testing.iterrows(), predicted_values):
            validation_predictions.append(
                {
                    "ticker": row.get("ticker"),
                    "session_date": row["session_date"],
                    TARGET_SESSION_COLUMN: row[TARGET_SESSION_COLUMN],
                    PREDICTION_TIMESTAMP_COLUMN: row[PREDICTION_TIMESTAMP_COLUMN],
                    "actual_return": float(row[TARGET_COLUMN]),
                    "predicted_return": float(predicted_value),
                }
            )

    test_start = holdout_start
    test_rows = eligible.iloc[test_start:].copy()
    if (
        not test_rows.empty
        and eligible.iloc[:test_start][TARGET_SESSION_COLUMN].max()
        > test_rows["session_date"].min()
    ):
        raise ValueError("Walk-forward training labels extend beyond the holdout cutoff")
    if model_name == "persistence":
        test_predicted_values = np.zeros(len(test_rows), dtype=float)
    else:
        estimator = make_regressor(model_name)
        if estimator is None:
            raise ValueError(f"No estimator is available for {model_name}")
        estimator.fit(
            eligible.iloc[:test_start].loc[:, list(feature_names)].to_numpy(dtype=float),
            eligible.iloc[:test_start][TARGET_COLUMN].to_numpy(dtype=float),
        )
        test_predicted_values = estimator.predict(
            test_rows.loc[:, list(feature_names)].to_numpy(dtype=float)
        )
    final_predictions = [
        {
            "ticker": row.get("ticker"),
            "session_date": row["session_date"],
            TARGET_SESSION_COLUMN: row[TARGET_SESSION_COLUMN],
            PREDICTION_TIMESTAMP_COLUMN: row[PREDICTION_TIMESTAMP_COLUMN],
            "actual_return": float(row[TARGET_COLUMN]),
            "predicted_return": float(predicted_value),
        }
        for (_, row), predicted_value in zip(
            test_rows.iterrows(),
            test_predicted_values,
        )
    ]
    prediction_frame = pd.DataFrame(final_predictions, columns=_prediction_columns())
    validation_frame = pd.DataFrame(
        validation_predictions,
        columns=_prediction_columns(),
    )
    evaluation_samples = len(prediction_frame)
    selection_samples = len(validation_frame)
    if (
        evaluation_samples < minimum_evaluation_samples
        or selection_samples < minimum_evaluation_samples
    ):
        status = PredictionEvaluationStatus.INSUFFICIENT_EVALUATION
        metrics = {
            "mae": None,
            "rmse": None,
            "r2": None,
            "directional_accuracy": None,
            "directional_coverage": None,
        }
    else:
        status = PredictionEvaluationStatus.AVAILABLE
        metrics = calculate_return_metrics(
            prediction_frame["actual_return"].to_numpy(),
            prediction_frame["predicted_return"].to_numpy(),
            minimum_samples=minimum_evaluation_samples,
        )
    selection_metrics = calculate_return_metrics(
        validation_frame["actual_return"].to_numpy(),
        validation_frame["predicted_return"].to_numpy(),
        minimum_samples=minimum_evaluation_samples,
    )
    return WalkForwardResult(
        status=status,
        available_samples=available_samples,
        evaluation_samples=evaluation_samples,
        predictions=prediction_frame,
        mae=metrics["mae"],
        rmse=metrics["rmse"],
        r2=metrics["r2"],
        directional_accuracy=metrics["directional_accuracy"],
        directional_coverage=metrics["directional_coverage"],
        selection_samples=selection_samples,
        selection_mae=selection_metrics["mae"],
        selection_rmse=selection_metrics["rmse"],
    )


def _prediction_columns() -> tuple[str, ...]:
    return (
        "ticker",
        "session_date",
        TARGET_SESSION_COLUMN,
        PREDICTION_TIMESTAMP_COLUMN,
        "actual_return",
        "predicted_return",
    )


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(columns=_prediction_columns())
