from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.config.settings import Settings
from heng_seng_agent.dashboard.metrics import (
    build_asset_metrics,
    dashboard_rankings,
    engagement_comparison,
    exchange_comparison,
    mentions_by_asset,
    sentiment_distribution,
    sentiment_trend,
    source_contribution,
)
from heng_seng_agent.dashboard.queries import (
    DashboardFilters,
    DashboardSnapshot,
    get_date_bounds,
    get_source_options,
    load_dashboard_snapshot,
    open_readonly_connection,
)


def _count_metric(
    *,
    table_available: bool,
    total: int,
) -> tuple[str, str]:
    if not table_available:
        return "Unavailable", "Database table is not present"
    if total == 0:
        return "0", "No matching persisted records for these filters"
    return f"{total:,}", "Persisted records in the selected date/source filters"


def _filter_values(
    database_path: Path,
) -> tuple[DashboardSnapshot, str | None, list[str]]:
    connection = open_readonly_connection(database_path)
    try:
        source_options = get_source_options(connection)
        date_bounds = get_date_bounds(connection)

        st.sidebar.header("Filters")
        exchange_label = st.sidebar.selectbox(
            "Exchange",
            ("All exchanges", "Hong Kong (HKEX)", "South Korea (KRX)"),
        )
        exchange = {
            "All exchanges": None,
            "Hong Kong (HKEX)": "HKEX",
            "South Korea (KRX)": "KRX",
        }[exchange_label]
        available_assets = [
            asset for asset in ASSETS
            if exchange is None or asset.exchange.value == exchange
        ]
        selected_tickers = st.sidebar.multiselect(
            "Ticker",
            options=[asset.ticker for asset in available_assets],
            format_func=lambda ticker: (
                f"{ticker} — "
                f"{next(asset.name for asset in available_assets if asset.ticker == ticker)}"
            ),
        )

        if date_bounds:
            earliest, latest = date_bounds
            default_start = max(earliest, latest - timedelta(days=29))
            default_end = latest
            min_date, max_date = earliest, latest
        else:
            max_date = datetime_today_utc()
            min_date = max_date - timedelta(days=29)
            default_start, default_end = min_date, max_date
        date_selection = st.sidebar.date_input(
            "Date range",
            value=(default_start, default_end),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_selection, (tuple, list)) and date_selection:
            start_date = date_selection[0]
            end_date = date_selection[-1]
        else:
            start_date = end_date = date_selection

        selected_sources = st.sidebar.multiselect(
            "Social/news source",
            options=source_options,
            default=source_options,
        )
        filters = DashboardFilters(
            exchange=exchange,
            tickers=tuple(selected_tickers),
            start_date=start_date,
            end_date=end_date,
            sources=tuple(selected_sources) if selected_sources != source_options else (),
        )
        snapshot = load_dashboard_snapshot(connection, filters)
        return snapshot, exchange, source_options
    finally:
        connection.close()


def datetime_today_utc() -> date:
    return datetime.now(timezone.utc).date()


def _render_empty_registry(message: str) -> None:
    st.info(message)
    registry = pd.DataFrame(
        [
            {
                "Company": asset.name,
                "Ticker": asset.ticker,
                "Exchange": asset.exchange.value,
            }
            for asset in ASSETS
        ]
    )
    st.dataframe(registry, width="stretch", hide_index=True)


def _render_freshness(snapshot: DashboardSnapshot) -> None:
    st.subheader("Data freshness and availability")
    st.caption(
        "Timestamps are the latest stored retrieval/analysis times; freshness "
        "does not imply that a source was collected on a fixed schedule."
    )
    
    display = snapshot.freshness.rename(
        columns={
            "source": "Dataset",
            "record_count": "Stored records",
            "last_updated_utc": "Last updated (UTC)",
            "status": "Availability",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)


def _render_rankings(asset_metrics: pd.DataFrame) -> None:
    rankings = dashboard_rankings(asset_metrics)
    st.subheader("Asset rankings")
    definitions = (
        ("Top by social mentions", "mentions"),
        ("Most positive sentiment", "positive_sentiment"),
        ("Most negative sentiment", "negative_sentiment"),
        ("Most bullish extracted direction", "bullish"),
        ("Most bearish extracted direction", "bearish"),
    )
    columns = st.columns(2)
    for index, (title, key) in enumerate(definitions):
        with columns[index % 2]:
            st.markdown(f"**{title}**")
            ranking = rankings[key]
            if ranking.empty:
                st.caption("No matching persisted observations.")
            else:
                st.dataframe(ranking, width="stretch", hide_index=True)


def _render_predictions(snapshot: DashboardSnapshot) -> None:
    st.subheader("Next-session price prediction")
    st.caption(
        "Predictions use persisted unadjusted Close observations and exchange "
        "sessions. They are estimates, not investment advice; no uncertainty "
        "interval is claimed."
    )
    if not snapshot.table_availability.get("price_predictions", False):
        st.info("Prediction tables are not present in this database.")
        return
    if snapshot.prediction_run is None:
        st.info("No prediction run has been persisted yet.")
        return

    run = snapshot.prediction_run
    st.caption(
        f"Latest run: {run['run_id']} · cutoff {run['data_cutoff_utc']} · "
        f"method {run['method_version']}"
    )
    if snapshot.prediction_rows.empty:
        st.info("The latest run has no predictions for the selected assets.")
    else:
        prediction_display = snapshot.prediction_rows.rename(
            columns={
                "ticker": "Ticker",
                "status": "Availability",
                "last_session_date": "Last session",
                "prediction_session_date": "Target session",
                "last_observed_price": "Last close",
                "predicted_return": "Predicted return",
                "predicted_next_price": "Predicted next close",
                "predicted_direction": "Direction",
                "model_used": "Model",
                "feature_set": "Feature set",
                "prediction_timestamp_utc": "Prediction timestamp (UTC)",
                "data_cutoff_utc": "Data cutoff (UTC)",
                "evaluation_mae": "Final holdout MAE (return)",
                "evaluation_rmse": "Final holdout RMSE (return)",
                "evaluation_r2": "Final holdout R²",
                "evaluation_directional_accuracy": "Final holdout directional accuracy",
                "evaluation_directional_coverage": "Final holdout directional coverage",
                "evaluation_samples": "Final holdout samples",
                "message": "Details",
            }
        )
        st.dataframe(prediction_display, width="stretch", hide_index=True)

    evaluations = snapshot.prediction_evaluation_rows
    if evaluations.empty:
        st.info("No model evaluation records are available for this run.")
        return
    st.markdown("**Per-asset model comparison**")
    st.caption(
        "Validation MAE/RMSE select the model. Reported test metrics use the "
        "separate final chronological holdout. Directional coverage is the "
        "fraction of non-neutral predictions."
    )

    # Explain the baseline and feature sets that lack historical coverage.
    st.info(
        "**Persistence baseline:** carries forward the last observed "
        "closing price. It is a benchmark, not a directional signal."
    )

    unavailable = evaluations[
        evaluations["status"].astype(str).str.lower()
        == "insufficient_training"
    ]
    if not unavailable.empty:
        unavailable_sets = sorted(
            unavailable["feature_set"].dropna().unique().tolist()
        )
        st.warning(
            "Some feature sets could not be evaluated because they lack "
            "sufficient historical training observations: "
            + ", ".join(unavailable_sets)
            + ". Recent sentiment records are not treated as historical "
            "observations."
        )
    st.dataframe(
        evaluations.rename(
            columns={
                "ticker": "Ticker",
                "feature_set": "Feature set",
                "model_name": "Model",
                "status": "Evaluation status",
                "available_samples": "Available samples",
                "selection_samples": "Validation samples",
                "selection_mae": "Validation MAE",
                "selection_rmse": "Validation RMSE",
                "evaluation_samples": "Final test samples",
                "mae": "Final test MAE (return)",
                "rmse": "Final test RMSE (return)",
                "r2": "Final test R²",
                "directional_accuracy": "Final test directional accuracy",
                "directional_coverage": "Final test directional coverage",
                "error_message": "Details",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_charts(
    snapshot: DashboardSnapshot,
    asset_metrics: pd.DataFrame,
) -> None:
    st.subheader("Visualizations")
    distribution = sentiment_distribution(snapshot.analysis_rows)
    trend = sentiment_trend(snapshot.analysis_rows)
    mentions = mentions_by_asset(asset_metrics)
    exchange_data = exchange_comparison(snapshot.comparison_analysis_rows)
    sources = source_contribution(snapshot.analysis_rows)
    engagement = engagement_comparison(snapshot.analysis_rows)

    first, second = st.columns(2)
    with first:
        st.markdown("**Sentiment distribution**")
        if snapshot.analysis_rows.empty:
            st.info("No persisted sentiment analyses match these filters.")
        else:
            chart = px.pie(
                distribution,
                names="sentiment",
                values="count",
                hole=0.45,
                color="sentiment",
                color_discrete_map={
                    "positive": "#2e8b57",
                    "negative": "#c0392b",
                    "neutral": "#7f8c8d",
                },
            )
            st.plotly_chart(chart, width="stretch")
    with second:
        st.markdown("**Sentiment trend (UTC publication date)**")
        if trend.empty:
            st.info("No trend data is available for this selection.")
        else:
            st.plotly_chart(
                px.line(
                    trend,
                    x="date",
                    y="weighted_score",
                    markers=True,
                    labels={
                        "date": "UTC date",
                        "weighted_score": "Engagement-weighted sentiment",
                    },
                ),
                width="stretch",
            )

    left, right = st.columns(2)
    with left:
        st.markdown("**Social mentions by asset**")
        if mentions.empty:
            st.info("No social posts match these filters.")
        else:
            st.plotly_chart(
                px.bar(
                    mentions,
                    x="ticker",
                    y="social_mentions",
                    hover_name="name",
                    labels={"ticker": "Ticker", "social_mentions": "Stored posts"},
                ),
                width="stretch",
            )
    with right:
        st.markdown("**Exchange sentiment comparison**")
        if exchange_data.empty:
            st.info("No persisted analyses are available for comparison.")
        else:
            st.plotly_chart(
                px.bar(
                    exchange_data,
                    x="exchange",
                    y="weighted_sentiment_score",
                    color="exchange",
                    hover_data=("analysis_rows",),
                    labels={
                        "exchange": "Exchange",
                        "weighted_sentiment_score": "Weighted sentiment score",
                    },
                ),
                width="stretch",
            )

    left, right = st.columns(2)
    with left:
        st.markdown("**Analyzed records by source**")
        if sources.empty:
            st.info("No source analysis records match these filters.")
        else:
            st.plotly_chart(
                px.bar(
                    sources,
                    x="source",
                    y="analysis_rows",
                    color="record_type",
                    barmode="group",
                    labels={"analysis_rows": "Ticker-linked analysis rows"},
                ),
                width="stretch",
            )
    with right:
        st.markdown("**Engagement-weighted sentiment by source**")
        if engagement.empty:
            st.info("No sentiment scores match these filters.")
        else:
            comparison = engagement.melt(
                id_vars=("source", "record_count"),
                value_vars=("unweighted_score", "weighted_score"),
                var_name="measure",
                value_name="sentiment_score",
            )
            st.plotly_chart(
                px.bar(
                    comparison,
                    x="source",
                    y="sentiment_score",
                    color="measure",
                    barmode="group",
                    hover_data=("record_count",),
                    labels={"sentiment_score": "Mean sentiment score"},
                ),
                width="stretch",
            )


def render_dashboard() -> None:
    st.set_page_config(
        page_title="Heng Seng Financial Intelligence",
        page_icon="📈",
        layout="wide",
    )
    st.title("Heng Seng Financial Intelligence Dashboard")
    st.caption(
        "Read-only view of persisted SQLite data. No live provider requests or "
        "synthetic observations are used."
    )
    settings = Settings()
    database_path = settings.sqlite_db_path
    if not database_path.is_file():
        _render_empty_registry(
            f"Database not found at `{database_path}`. Run ingestion and analysis "
            "commands before expecting market, news, or sentiment results."
        )
        return

    try:
        snapshot, exchange, _ = _filter_values(database_path)
    except (sqlite3.Error, OSError, ValueError) as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        return

    asset_metrics = build_asset_metrics(snapshot)
    selected_assets = len(asset_metrics)
    social_total = snapshot.social_total_count or 0
    news_total = snapshot.news_total_count or 0
    market_covered = int(asset_metrics["latest_close"].notna().sum())
    analysed_assets = int(asset_metrics["sentiment_score"].notna().sum())
    market_coverage = (
        f"{market_covered}/{selected_assets}"
        if snapshot.table_availability["market_observations"]
        else "Unavailable"
    )
    sentiment_coverage = (
        f"{analysed_assets}/{selected_assets}"
        if snapshot.table_availability["financial_analyses"]
        else "Unavailable"
    )

    top_metrics = st.columns(5)
    top_metrics[0].metric("Configured assets", "10", "5 per exchange")
    social_display, social_help = _count_metric(
        table_available=snapshot.table_availability["social_posts"],
        total=social_total,
    )
    top_metrics[1].metric("Stored social mentions", social_display, help=social_help)
    news_display, news_help = _count_metric(
        table_available=snapshot.table_availability["news_articles"],
        total=news_total,
    )
    top_metrics[2].metric("Stored news articles", news_display, help=news_help)
    top_metrics[3].metric(
        "Assets with market data",
        market_coverage,
        help=(
            "Within the selected date range; prices are provider-reported Close."
            if snapshot.table_availability["market_observations"]
            else "Market observations table is not present."
        ),
    )
    top_metrics[4].metric(
        "Assets with sentiment",
        sentiment_coverage,
        help=(
            "Assets with persisted analysis rows in the selected filters."
            if snapshot.table_availability["financial_analyses"]
            else "Financial analyses table is not present."
        ),
    )

    if not any(snapshot.table_availability.values()):
        st.info(
            "This SQLite file has no recognized Milestone 1–4 tables. Only the "
            "configured asset registry is shown; no data has been generated."
        )
    _render_freshness(snapshot)

    st.subheader("Asset-level analysis")
    st.caption(
        "Prices and recent performance use unadjusted Close within the selected "
        "date range. Missing values are left blank and labeled by availability."
    )
    display_columns = (
        "name",
        "ticker",
        "exchange",
        "currency",
        "latest_close",
        "latest_close_date",
        "recent_performance_pct",
        "social_mentions",
        "social_data_status",
        "news_articles",
        "news_data_status",
        "positive_count",
        "negative_count",
        "neutral_count",
        "sentiment_score",
        "sentiment_data_status",
        "direction",
        "bullish_count",
        "bearish_count",
        "neutral_direction_count",
        "trading_stance",
        "support_level",
        "support_currency",
        "support_evidence",
        "resistance_level",
        "resistance_currency",
        "resistance_evidence",
        "market_data_status",
    )
    st.dataframe(
        asset_metrics.reindex(columns=display_columns).rename(
            columns={
                "name": "Company",
                "ticker": "Ticker",
                "exchange": "Exchange",
                "currency": "Currency",
                "latest_close": "Latest close",
                "latest_close_date": "Session date",
                "recent_performance_pct": "Selected-period return (%)",
                "social_mentions": "Social mentions",
                "social_data_status": "Social availability",
                "news_articles": "News articles",
                "news_data_status": "News availability",
                "positive_count": "Positive",
                "negative_count": "Negative",
                "neutral_count": "Neutral",
                "sentiment_score": "Aggregate sentiment",
                "sentiment_data_status": "Analysis availability",
                "direction": "Extracted direction",
                "bullish_count": "Bullish",
                "bearish_count": "Bearish",
                "neutral_direction_count": "Neutral direction",
                "trading_stance": "Trading stance",
                "support_level": "Support",
                "support_currency": "Support currency",
                "support_evidence": "Support evidence",
                "resistance_level": "Resistance",
                "resistance_currency": "Resistance currency",
                "resistance_evidence": "Resistance evidence",
                "market_data_status": "Market availability",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    _render_rankings(asset_metrics)
    _render_predictions(snapshot)
    _render_charts(snapshot, asset_metrics)
    st.caption(
        "Exchange view: "
        + ("all exchanges" if exchange is None else exchange)
        + ". Article rows associated with multiple tickers are counted once per "
        "ticker in asset-level metrics."
    )


def main() -> None:
    render_dashboard()


if __name__ == "__main__":
    main()
