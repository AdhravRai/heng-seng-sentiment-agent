from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone

import exchange_calendars as xc
import numpy as np
import pandas as pd
import pytest

from heng_seng_agent.domain.models import (
    PredictionEvaluation,
    PredictionEvaluationStatus,
)
from heng_seng_agent.cli import main
from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.dashboard.queries import (
    DashboardFilters,
    load_dashboard_snapshot,
)
from heng_seng_agent.prediction.evaluation import (
    chronological_walk_forward_splits,
    calculate_return_metrics,
    classify_return_direction,
    evaluate_walk_forward,
)
from heng_seng_agent.prediction import evaluation as evaluation_module
from heng_seng_agent.prediction.features import (
    PREDICTION_TIMESTAMP_COLUMN,
    TARGET_COLUMN,
    TARGET_SESSION_COLUMN,
    build_asset_feature_frame,
    build_market_features,
    calculate_rsi_wilder,
    sentiment_features_for_cutoff,
)
from heng_seng_agent.prediction.service import (
    _prediction_for_asset,
    price_from_return,
    run_price_prediction,
)
from heng_seng_agent.prediction import service as prediction_service


UTC = timezone.utc
ASSET = ASSETS[0]


def _sessions(asset=ASSET, start="2024-01-02", end="2024-03-29"):
    return list(
        xc.get_calendar(asset.exchange_calendar).sessions_in_range(
            pd.Timestamp(start),
            pd.Timestamp(end),
        )
    )


def _market_rows(asset, sessions, *, omit=(), close_offset=0.0):
    calendar = xc.get_calendar(asset.exchange_calendar)
    omitted = set(omit)
    rows = []
    for index, session in enumerate(sessions):
        session_date = session.date()
        if session_date in omitted:
            continue
        session_close = calendar.schedule.loc[session, "close"].to_pydatetime()
        session_close = session_close.astimezone(UTC)
        close = 100.0 + index * 0.2 + close_offset
        rows.append(
            {
                "ticker": asset.ticker,
                "source": "yfinance",
                "session_date": session_date.isoformat(),
                "session_close_utc": session_close.isoformat(
                    timespec="microseconds"
                ),
                "retrieved_at_utc": (
                    session_close + timedelta(minutes=2)
                ).isoformat(timespec="microseconds"),
                "close": close,
                "volume": 1000 + index,
            }
        )
    return pd.DataFrame(rows)


def test_market_indicators_are_backward_only_and_rsi_uses_wilder_seed():
    close = pd.Series([100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100,
                       101, 100, 101, 100], dtype=float)
    rsi = calculate_rsi_wilder(close, period=14)

    assert rsi.iloc[:14].isna().all()
    assert rsi.iloc[14] == pytest.approx(50.0)

    frame = build_market_features(
        pd.DataFrame(
            {
                "close": [100.0, 110.0, 105.0, 120.0, 130.0, 125.0],
                "volume": [10, 20, 30, 40, 50, 60],
            }
        )
    )
    assert frame["return_1"].iloc[1] == pytest.approx(0.1)
    assert frame["ma_gap_5"].iloc[4] == pytest.approx(
        130.0 / np.mean([100, 110, 105, 120, 130]) - 1
    )
    assert frame["return_20"].isna().all()


def test_log_volume_change_stays_finite_for_extreme_volume_scales():
    features = build_market_features(
        pd.DataFrame(
            {
                "close": [100.0, 101.0, 102.0],
                "volume": [1.0, 1_000_000_000.0, 0.0],
            }
        )
    )

    assert features["volume_change_1"].iloc[1] == pytest.approx(
        math.log1p(1_000_000_000.0) - math.log1p(1.0)
    )
    assert features["volume_change_1"].abs().max() < 25


def test_calendar_alignment_preserves_middle_gap_without_filling():
    sessions = _sessions(end="2024-01-31")
    session_days = [session.date() for session in sessions]
    missing_day = session_days[len(session_days) // 2]
    market = _market_rows(ASSET, sessions, omit=(missing_day,))

    result = build_asset_feature_frame(
        ASSET,
        market,
        pd.DataFrame(columns=("ticker", "source_id", "published_at_utc", "collected_at_utc")),
        pd.DataFrame(
            columns=(
                "ticker", "source_id", "record_type", "published_at_utc",
                "source_published_at_utc", "source_collected_at_utc",
                "analyzed_at_utc", "sentiment_score",
            )
        ),
        data_cutoff_utc=datetime(2024, 2, 1, tzinfo=UTC),
    )
    frame = result.frame.set_index("session_date")

    assert missing_day in frame.index
    assert math.isnan(frame.loc[missing_day, "close"])
    assert frame.loc[session_days[0], TARGET_SESSION_COLUMN] == session_days[1]
    assert frame.loc[session_days[0], TARGET_COLUMN] == pytest.approx(0.002)
    prior_day = session_days[session_days.index(missing_day) - 1]
    assert frame.loc[prior_day, TARGET_SESSION_COLUMN] == missing_day
    assert math.isnan(frame.loc[prior_day, TARGET_COLUMN])
    assert date(2024, 1, 6) not in frame.index
    assert len(frame) == len(sessions)


@pytest.mark.parametrize("asset", (ASSETS[0], ASSETS[5]), ids=("XHKG", "XKRX"))
def test_calendar_target_and_close_follow_each_asset_exchange(asset):
    sessions = _sessions(asset, end="2024-01-19")
    market = _market_rows(asset, sessions)
    result = build_asset_feature_frame(
        asset,
        market,
        pd.DataFrame(),
        pd.DataFrame(),
        data_cutoff_utc=datetime(2024, 1, 20, tzinfo=UTC),
    )
    first = result.frame.iloc[0]
    expected_close = (
        xc.get_calendar(asset.exchange_calendar)
        .schedule.loc[sessions[0], "close"]
        .to_pydatetime()
        .astimezone(UTC)
    )

    assert first["session_date"] == sessions[0].date()
    assert first[TARGET_SESSION_COLUMN] == sessions[1].date()
    assert first["session_close_utc"] == expected_close


def test_market_observations_after_data_cutoff_are_rejected():
    sessions = _sessions(end="2024-01-12")
    market = _market_rows(ASSET, sessions)
    market.loc[0, "retrieved_at_utc"] = datetime(
        2024, 2, 1, tzinfo=UTC
    ).isoformat()
    result = build_asset_feature_frame(
        ASSET,
        market,
        pd.DataFrame(),
        pd.DataFrame(),
        data_cutoff_utc=datetime(2024, 1, 20, tzinfo=UTC),
    )
    assert result.rejected_market_rows == 1
    assert result.frame["close"].notna().sum() == len(sessions) - 1


def test_sentiment_features_exclude_information_unavailable_at_cutoff():
    cutoff = datetime(2026, 1, 20, 8, tzinfo=UTC)
    earlier = cutoff - timedelta(hours=2)
    collected = cutoff - timedelta(hours=1)
    social_posts = pd.DataFrame(
        [
            {"source_id": "s1", "ticker": ASSET.ticker,
             "published_at_utc": earlier, "collected_at_utc": collected},
            {"source_id": "s2", "ticker": ASSET.ticker,
             "published_at_utc": earlier, "collected_at_utc": collected},
            {"source_id": "future", "ticker": ASSET.ticker,
             "published_at_utc": cutoff + timedelta(seconds=1),
             "collected_at_utc": collected},
            {"source_id": "late", "ticker": ASSET.ticker,
             "published_at_utc": earlier, "collected_at_utc": cutoff + timedelta(seconds=1)},
        ]
    )
    analyses = pd.DataFrame(
        [
            {
                "record_type": "social",
                "source_id": "s1",
                "ticker": ASSET.ticker,
                "published_at_utc": earlier,
                "source_published_at_utc": earlier,
                "source_collected_at_utc": collected,
                "analyzed_at_utc": cutoff - timedelta(seconds=1),
                "sentiment_score": 0.6,
                "likes": 1_000_000,
                "views": None,
                "comments": None,
                "reposts": None,
            },
            {
                "record_type": "social",
                "source_id": "s2",
                "ticker": ASSET.ticker,
                "published_at_utc": earlier,
                "source_published_at_utc": earlier,
                "source_collected_at_utc": collected,
                "analyzed_at_utc": cutoff - timedelta(seconds=1),
                "sentiment_score": -0.3,
            },
            {
                "record_type": "social",
                "source_id": "future-analysis",
                "ticker": ASSET.ticker,
                "published_at_utc": earlier,
                "source_published_at_utc": earlier,
                "source_collected_at_utc": collected,
                "analyzed_at_utc": cutoff + timedelta(seconds=1),
                "sentiment_score": 1.0,
            },
            {
                "record_type": "news",
                "source_id": "news",
                "ticker": ASSET.ticker,
                "published_at_utc": earlier,
                "source_published_at_utc": earlier,
                "source_collected_at_utc": collected,
                "analyzed_at_utc": cutoff - timedelta(seconds=1),
                "sentiment_score": 0.4,
                "relevance_score": 0.5,
            },
            {
                "record_type": "news",
                "source_id": "future-news",
                "ticker": ASSET.ticker,
                "published_at_utc": earlier,
                "source_published_at_utc": cutoff + timedelta(seconds=1),
                "source_collected_at_utc": collected,
                "analyzed_at_utc": cutoff - timedelta(seconds=1),
                "sentiment_score": 1.0,
                "relevance_score": 1.0,
            },
        ]
    )

    features = sentiment_features_for_cutoff(
        ASSET.ticker,
        cutoff,
        social_posts,
        analyses,
    )

    assert features["social_mention_count_10d"] == 2
    assert features["social_sentiment_mean_10d"] == pytest.approx(0.15)
    assert features["engagement_weighted_sentiment_10d"] == pytest.approx(0.3)
    assert features["news_sentiment_mean_10d"] == pytest.approx(0.4)


def test_walk_forward_splits_expand_only_into_past():
    splits = list(
        chronological_walk_forward_splits(
            10,
            initial_train_size=4,
            test_size=2,
        )
    )
    assert [item.tolist() for item in splits[0]] == [
        [0, 1, 2, 3],
        [4, 5],
    ]
    assert [item.tolist() for item in splits[1]] == [
        [0, 1, 2, 3, 4, 5],
        [6, 7],
    ]
    assert splits[-1][1].tolist() == [8, 9]


def test_persistence_metrics_and_insufficient_evaluation():
    metrics = calculate_return_metrics(
        [0.1, -0.1, 0.05],
        [0.0, 0.0, 0.0],
    )
    assert metrics["mae"] == pytest.approx(0.25 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(0.0075))
    assert metrics["directional_accuracy"] is None
    assert metrics["directional_coverage"] == 0.0
    assert classify_return_direction(0.0001).value == "neutral"
    assert classify_return_direction(-0.0001).value == "neutral"
    assert calculate_return_metrics([0.1], [0.0], minimum_samples=2) == {
        "mae": None,
        "rmse": None,
        "r2": None,
        "directional_accuracy": None,
        "directional_coverage": None,
    }


def _walk_forward_frame(count: int = 12) -> pd.DataFrame:
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(count + 1)]
    return pd.DataFrame(
        {
            "session_date": dates[:-1],
            TARGET_SESSION_COLUMN: dates[1:],
            PREDICTION_TIMESTAMP_COLUMN: [
                datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=index)
                for index in range(count)
            ],
            "feature": np.arange(count, dtype=float),
            TARGET_COLUMN: np.linspace(-0.02, 0.03, count),
        }
    )


def test_ridge_scaler_fits_only_each_chronological_training_fold(monkeypatch):
    fitted_values = []
    original_scaler = evaluation_module.StandardScaler

    class RecordingScaler(original_scaler):
        def fit(self, values, y=None, sample_weight=None):
            fitted_values.append(np.asarray(values).copy())
            return super().fit(values, y, sample_weight)

    monkeypatch.setattr(evaluation_module, "StandardScaler", RecordingScaler)
    evaluate_walk_forward(
        _walk_forward_frame(),
        ("feature",),
        "ridge",
        initial_train_size=4,
        test_size=2,
        minimum_evaluation_samples=2,
    )

    assert [values[:, 0].tolist() for values in fitted_values] == [
        [0.0, 1.0, 2.0, 3.0],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        list(map(float, range(8))),
        list(map(float, range(10))),
    ]


def test_final_holdout_labels_do_not_change_validation_selection_metrics():
    frame = _walk_forward_frame()
    changed_holdout = frame.copy()
    changed_holdout.loc[8:, TARGET_COLUMN] += 0.5

    baseline = evaluate_walk_forward(
        frame,
        ("feature",),
        "persistence",
        initial_train_size=4,
        test_size=4,
        minimum_evaluation_samples=2,
    )
    changed = evaluate_walk_forward(
        changed_holdout,
        ("feature",),
        "persistence",
        initial_train_size=4,
        test_size=4,
        minimum_evaluation_samples=2,
    )

    assert baseline.selection_mae == pytest.approx(changed.selection_mae)
    assert baseline.mae != pytest.approx(changed.mae)
    assert baseline.predictions["session_date"].tolist() == list(
        changed_holdout.loc[8:, "session_date"]
    )


def test_models_use_identical_final_holdout_dates():
    frame = _walk_forward_frame()
    outputs = [
        evaluate_walk_forward(
            frame,
            ("feature",),
            candidate,
            initial_train_size=4,
            test_size=2,
            minimum_evaluation_samples=2,
        )
        for candidate in ("persistence", "ridge", "random_forest")
    ]

    assert all(
        result.predictions["session_date"].tolist()
        == outputs[0].predictions["session_date"].tolist()
        for result in outputs
    )
    assert outputs[0].predictions["session_date"].tolist() == list(
        frame.loc[10:, "session_date"]
    )
    assert all(result.status.value == "available" for result in outputs)


def test_forecast_model_selection_uses_validation_not_holdout_metrics(monkeypatch):
    sessions = _sessions(end="2025-06-30")[-120:]
    market = _market_rows(ASSET, sessions)
    frame = build_asset_feature_frame(
        ASSET,
        market,
        pd.DataFrame(),
        pd.DataFrame(),
        data_cutoff_utc=datetime(2025, 7, 1, tzinfo=UTC),
    ).frame
    evaluations = {}
    for model_name, selection_mae, test_mae in (
        ("ridge", 0.001, 0.2),
        ("persistence", 0.002, 0.0),
    ):
        evaluations[("market_only", model_name)] = PredictionEvaluation(
            run_id="test-run",
            ticker=ASSET.ticker,
            feature_set="market_only",
            model_name=model_name,
            status=PredictionEvaluationStatus.AVAILABLE,
            available_samples=100,
            evaluation_samples=20,
            mae=test_mae,
            rmse=test_mae,
            directional_accuracy=0.5,
            directional_coverage=1.0,
            selection_samples=60,
            selection_mae=selection_mae,
            selection_rmse=selection_mae,
        )
    monkeypatch.setattr(
        prediction_service,
        "fit_model_predict",
        lambda model_name, training_rows, feature_names, prediction_row: 0.01,
    )

    prediction = _prediction_for_asset(
        run_id="test-run",
        asset=ASSET,
        frame=frame,
        social_posts=pd.DataFrame(),
        analyses=pd.DataFrame(),
        evaluations=evaluations,
        cutoff=datetime(2025, 7, 1, tzinfo=UTC),
        min_training_samples=30,
    )

    assert prediction.model_used == "ridge"
    assert prediction.evaluation_mae == pytest.approx(0.2)


def test_walk_forward_evaluation_starts_after_initial_training_window():
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(9)]
    frame = pd.DataFrame(
        {
            "session_date": dates[:-1],
            TARGET_SESSION_COLUMN: dates[1:],
            PREDICTION_TIMESTAMP_COLUMN: [
                datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=index)
                for index in range(8)
            ],
            "feature": np.arange(8, dtype=float),
            TARGET_COLUMN: np.arange(8, dtype=float) / 100,
        }
    )
    result = evaluate_walk_forward(
        frame,
        ("feature",),
        "persistence",
        initial_train_size=4,
        test_size=2,
        minimum_evaluation_samples=2,
    )

    assert result.evaluation_samples == 2
    assert result.predictions["session_date"].tolist() == dates[6:8]
    assert result.predictions[TARGET_SESSION_COLUMN].tolist() == dates[7:9]
    assert result.predictions["predicted_return"].eq(0.0).all()
    assert result.mae is not None


def test_insufficient_training_does_not_report_metrics():
    frame = pd.DataFrame(
        {
            "session_date": [date(2024, 1, 1), date(2024, 1, 2)],
            TARGET_SESSION_COLUMN: [date(2024, 1, 2), date(2024, 1, 3)],
            PREDICTION_TIMESTAMP_COLUMN: [
                datetime(2024, 1, 1, tzinfo=UTC),
                datetime(2024, 1, 2, tzinfo=UTC),
            ],
            "feature": [1.0, 2.0],
            TARGET_COLUMN: [0.1, 0.2],
        }
    )
    result = evaluate_walk_forward(
        frame,
        ("feature",),
        "ridge",
        initial_train_size=3,
        minimum_evaluation_samples=2,
    )
    assert result.available_samples == 2
    assert result.evaluation_samples == 0
    assert result.mae is None
    assert result.r2 is None


def test_price_conversion_rejects_invalid_returns():
    assert price_from_return(200.0, 0.05) == pytest.approx(210.0)
    with pytest.raises(ValueError):
        price_from_return(200.0, -1.0)
    with pytest.raises(ValueError):
        price_from_return(0.0, 0.05)


def test_sqlite_pipeline_persists_predictions_and_evaluations(tmp_path):
    connection = initialize_database(tmp_path / "prediction.sqlite")
    asset = ASSET
    calendar = xc.get_calendar(asset.exchange_calendar)
    sessions = _sessions(
        asset,
        start="2024-01-02",
        end="2025-06-30",
    )[-140:]
    for index, session in enumerate(sessions):
        session_close = calendar.schedule.loc[session, "close"].to_pydatetime()
        session_close = session_close.astimezone(UTC)
        close = 100.0 + index * 0.2 + math.sin(index / 4)
        connection.execute(
            """
            INSERT INTO market_observations (
                observation_id, ticker, exchange, provider_symbol, source,
                session_date, session_close_utc, open, high, low, close,
                adjusted_close, volume, currency, retrieved_at_utc,
                provider_payload_hash
            ) VALUES (?, ?, ?, '0700.HK', 'yfinance', ?, ?, ?, ?, ?, ?,
                NULL, ?, 'HKD', ?, ?)
            """,
            (
                f"obs-{index}",
                asset.ticker,
                asset.exchange.value,
                session.date().isoformat(),
                session_close.isoformat(timespec="microseconds"),
                close - 0.2,
                close + 1,
                close - 1,
                close,
                1000 + index,
                (session_close + timedelta(minutes=2)).isoformat(
                    timespec="microseconds"
                ),
                f"{index:064x}",
            ),
        )
    connection.commit()

    cutoff = datetime(2025, 7, 1, tzinfo=UTC)
    result = run_price_prediction(
        connection,
        clock=lambda: cutoff,
        min_training_samples=40,
        min_evaluation_samples=5,
    )
    prediction_rows = connection.execute(
        "SELECT * FROM price_predictions WHERE run_id = ?",
        (result.run_id,),
    ).fetchall()
    evaluation_rows = connection.execute(
        "SELECT * FROM prediction_evaluations WHERE run_id = ?",
        (result.run_id,),
    ).fetchall()
    stored_market_prediction = connection.execute(
        "SELECT * FROM price_predictions WHERE run_id = ? AND ticker = ?",
        (result.run_id, asset.ticker),
    ).fetchone()
    metadata_row = connection.execute(
        "SELECT metadata_json FROM prediction_runs WHERE run_id = ?",
        (result.run_id,),
    ).fetchone()
    dashboard_snapshot = load_dashboard_snapshot(
        connection,
        DashboardFilters(exchange="HKEX", tickers=(asset.ticker,)),
    )
    connection.close()

    assert len(prediction_rows) == 10
    assert len(evaluation_rows) == 90
    assert {item.feature_set for item in result.evaluations} == {
        "market_only",
        "market_social",
        "market_social_news",
    }
    assert {item.model_name for item in result.evaluations} == {
        "persistence",
        "ridge",
        "random_forest",
    }
    assert stored_market_prediction["predicted_next_price"] == pytest.approx(
        stored_market_prediction["last_observed_price"]
        * (1 + stored_market_prediction["predicted_return"])
    )
    assert stored_market_prediction["prediction_session_date"] is not None
    assert json.loads(metadata_row["metadata_json"])["random_seed"] == 42
    assert sum(
        item.predicted_next_price is not None for item in result.predictions
    ) == 1
    assert dashboard_snapshot.prediction_run["run_id"] == result.run_id
    assert dashboard_snapshot.prediction_rows["ticker"].tolist() == [asset.ticker]
    assert set(dashboard_snapshot.prediction_evaluation_rows["ticker"]) == {
        asset.ticker,
    }


def test_prediction_cli_handles_empty_database_without_fabricating_prices(
    tmp_path,
    capsys,
):
    database_path = tmp_path / "empty-prediction.sqlite"
    exit_code = main(
        [
            "predict",
            "run",
            "--db-path",
            str(database_path),
            "--min-training-samples",
            "5",
            "--min-evaluation-samples",
            "3",
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert output["status"] == "not_collected"
    assert output["assets_with_predictions"] == 0
    assert len(output["predictions"]) == 10
    assert all(
        prediction["predicted_next_price"] is None
        for prediction in output["predictions"]
    )
