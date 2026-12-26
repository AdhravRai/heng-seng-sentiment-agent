from __future__ import annotations

import pandas as pd

from heng_seng_agent.analysis import engagement_weight
from heng_seng_agent.dashboard.queries import DashboardSnapshot


_SENTIMENT_LABELS = ("positive", "negative", "neutral")
_ENGAGEMENT_COLUMNS = ("views", "likes", "comments", "reposts")


def _row_weight(row: pd.Series) -> float:
    metrics = tuple(
        None if pd.isna(row[column]) else int(row[column])
        for column in _ENGAGEMENT_COLUMNS
    )
    return engagement_weight(*metrics)


def _status(
    *,
    table_available: bool,
    stored_records: int | None,
    selected_records: int,
    label: str,
) -> str:
    if not table_available:
        return "schema unavailable"
    if not stored_records:
        return f"no {label} collected"
    if not selected_records:
        return f"no {label} for selected filters"
    return "available"


def build_asset_metrics(snapshot: DashboardSnapshot) -> pd.DataFrame:
    assets = snapshot.asset_registry.copy()
    social = snapshot.social_counts.set_index("ticker")["social_mentions"].to_dict()
    news = snapshot.news_counts.set_index("ticker")["news_articles"].to_dict()
    freshness = snapshot.freshness.set_index("source")
    analysis_groups = {
        ticker: group
        for ticker, group in snapshot.analysis_rows.groupby("ticker")
    }
    market_groups = {
        ticker: group
        for ticker, group in snapshot.market_rows.groupby("ticker")
    }
    freshness_by_source = {
        source: (
            int(row["record_count"])
            if pd.notna(row["record_count"])
            else None
        )
        for source, row in freshness.iterrows()
    }

    values: list[dict[str, object]] = []
    for asset in assets.to_dict("records"):
        ticker = asset["ticker"]
        social_count = int(social.get(ticker, 0)) if snapshot.table_availability[
            "social_posts"
        ] else None
        news_count = int(news.get(ticker, 0)) if snapshot.table_availability[
            "news_articles"
        ] else None
        selected_analyses = analysis_groups.get(ticker)
        if selected_analyses is not None and not selected_analyses.empty:
            label_counts = selected_analyses["sentiment_label"].value_counts()
            sentiment_counts = {
                f"{label}_count": int(label_counts.get(label, 0))
                for label in _SENTIMENT_LABELS
            }
            weights = selected_analyses.apply(_row_weight, axis=1)
            scores = pd.to_numeric(
                selected_analyses["sentiment_score"],
                errors="coerce",
            )
            usable_scores = scores.notna()
            total_weight = float(weights[usable_scores].sum())
            sentiment_score = (
                float((scores[usable_scores] * weights[usable_scores]).sum() / total_weight)
                if total_weight > 0
                else None
            )

            extracted = selected_analyses[
                pd.to_numeric(
                    selected_analyses["extraction_confidence"],
                    errors="coerce",
                ).fillna(0)
                > 0
            ]
            direction_counts = extracted["direction"].value_counts()
            bullish_count = int(direction_counts.get("bullish", 0))
            bearish_count = int(direction_counts.get("bearish", 0))
            neutral_direction_count = int(direction_counts.get("neutral", 0))
            direction_values = {
                "bullish": bullish_count,
                "bearish": bearish_count,
                "neutral": neutral_direction_count,
            }
            direction = (
                max(direction_values, key=direction_values.get)
                if extracted.empty is False
                and list(direction_values.values()).count(max(direction_values.values())) == 1
                else ("neutral" if not extracted.empty else None)
            )
            stance = _latest_value(
                selected_analyses,
                "trading_stance",
                "stance_evidence",
            )
            support = _latest_level(
                selected_analyses,
                "support_level",
                "support_currency",
                "support_evidence",
            )
            resistance = _latest_level(
                selected_analyses,
                "resistance_level",
                "resistance_currency",
                "resistance_evidence",
            )
        else:
            sentiment_counts = {
                f"{label}_count": None for label in _SENTIMENT_LABELS
            }
            sentiment_score = None
            bullish_count = None
            bearish_count = None
            neutral_direction_count = None
            direction = None
            stance = None
            support = (None, None, None)
            resistance = (None, None, None)

        market = market_groups.get(ticker)
        latest_close = latest_close_date = performance = None
        if market is not None and not market.empty:
            ordered = market.sort_values(["session_date", "source"])
            latest_row = ordered.iloc[-1]
            latest_close = float(latest_row["close"])
            latest_close_date = latest_row["session_date"]
            closes = pd.to_numeric(ordered["close"], errors="coerce").dropna()
            if len(closes) >= 2 and float(closes.iloc[0]) != 0:
                performance = (
                    float(closes.iloc[-1]) / float(closes.iloc[0]) - 1.0
                ) * 100.0

        values.append(
            {
                **asset,
                "social_mentions": social_count,
                "social_data_status": _status(
                    table_available=snapshot.table_availability["social_posts"],
                    stored_records=freshness_by_source.get("Social"),
                    selected_records=social_count or 0,
                    label="social records",
                ),
                "news_articles": news_count,
                "news_data_status": _status(
                    table_available=snapshot.table_availability["news_articles"],
                    stored_records=freshness_by_source.get("News"),
                    selected_records=news_count or 0,
                    label="news articles",
                ),
                **sentiment_counts,
                "sentiment_score": sentiment_score,
                "sentiment_data_status": _status(
                    table_available=snapshot.table_availability["financial_analyses"],
                    stored_records=freshness_by_source.get("Analysis"),
                    selected_records=(
                        len(selected_analyses)
                        if selected_analyses is not None
                        else 0
                    ),
                    label="sentiment analyses",
                ),
                "direction": direction,
                "bullish_count": bullish_count,
                "bearish_count": bearish_count,
                "neutral_direction_count": neutral_direction_count,
                "trading_stance": stance,
                "support_level": support[0],
                "support_currency": support[1],
                "support_evidence": support[2],
                "resistance_level": resistance[0],
                "resistance_currency": resistance[1],
                "resistance_evidence": resistance[2],
                "latest_close": latest_close,
                "latest_close_date": latest_close_date,
                "recent_performance_pct": performance,
                "market_data_status": _status(
                    table_available=snapshot.table_availability["market_observations"],
                    stored_records=freshness_by_source.get("Market"),
                    selected_records=len(market) if market is not None else 0,
                    label="market observations",
                ),
            }
        )
    return pd.DataFrame(values)


def _latest_value(
    rows: pd.DataFrame,
    value_column: str,
    evidence_column: str,
) -> str | None:
    eligible = rows[rows[value_column].notna() & rows[evidence_column].notna()]
    if eligible.empty:
        return None
    latest = eligible.sort_values("analyzed_at_utc").iloc[-1]
    return str(latest[value_column])


def _latest_level(
    rows: pd.DataFrame,
    value_column: str,
    currency_column: str,
    evidence_column: str,
) -> tuple[float | None, str | None, str | None]:
    eligible = rows[rows[value_column].notna() & rows[evidence_column].notna()]
    if eligible.empty:
        return None, None, None
    latest = eligible.sort_values("analyzed_at_utc").iloc[-1]
    currency = latest[currency_column]
    return (
        float(latest[value_column]),
        str(currency) if pd.notna(currency) else None,
        str(latest[evidence_column]),
    )


def sentiment_distribution(analysis_rows: pd.DataFrame) -> pd.DataFrame:
    counts = analysis_rows["sentiment_label"].value_counts() if not analysis_rows.empty else {}
    return pd.DataFrame(
        {
            "sentiment": _SENTIMENT_LABELS,
            "count": [int(counts.get(label, 0)) for label in _SENTIMENT_LABELS],
        }
    )


def sentiment_trend(analysis_rows: pd.DataFrame) -> pd.DataFrame:
    if analysis_rows.empty:
        return pd.DataFrame(columns=("date", "weighted_score", "record_count"))
    frame = analysis_rows.copy()
    frame["published_at_utc"] = pd.to_datetime(
        frame["published_at_utc"],
        utc=True,
        errors="coerce",
    )
    frame["sentiment_score"] = pd.to_numeric(
        frame["sentiment_score"],
        errors="coerce",
    )
    frame = frame.dropna(subset=("published_at_utc", "sentiment_score"))
    if frame.empty:
        return pd.DataFrame(columns=("date", "weighted_score", "record_count"))
    frame["date"] = frame["published_at_utc"].dt.date
    frame["weight"] = frame.apply(_row_weight, axis=1)
    frame["weighted_value"] = frame["sentiment_score"] * frame["weight"]
    grouped = frame.groupby("date", as_index=False).agg(
        weighted_value=("weighted_value", "sum"),
        total_weight=("weight", "sum"),
        record_count=("analysis_id", "count"),
    )
    grouped["weighted_score"] = grouped["weighted_value"] / grouped["total_weight"]
    return grouped[["date", "weighted_score", "record_count"]]


def mentions_by_asset(asset_metrics: pd.DataFrame) -> pd.DataFrame:
    if asset_metrics.empty or "social_mentions" not in asset_metrics:
        return pd.DataFrame(columns=("ticker", "name", "social_mentions"))
    available = asset_metrics.dropna(subset=("social_mentions",)).copy()
    available = available[available["social_mentions"] > 0]
    return available.sort_values(
        ["social_mentions", "ticker"],
        ascending=(False, True),
    )[["ticker", "name", "social_mentions"]]


def source_contribution(analysis_rows: pd.DataFrame) -> pd.DataFrame:
    columns = ("source", "record_type", "analysis_rows")
    if analysis_rows.empty:
        return pd.DataFrame(columns=columns)
    return (
        analysis_rows.groupby(["source", "record_type"], as_index=False)
        .size()
        .rename(columns={"size": "analysis_rows"})
        .sort_values(["analysis_rows", "source"], ascending=(False, True))
    )


def engagement_comparison(analysis_rows: pd.DataFrame) -> pd.DataFrame:
    columns = ("source", "unweighted_score", "weighted_score", "record_count")
    if analysis_rows.empty:
        return pd.DataFrame(columns=columns)
    frame = analysis_rows.copy()
    frame["sentiment_score"] = pd.to_numeric(
        frame["sentiment_score"],
        errors="coerce",
    )
    frame = frame.dropna(subset=("sentiment_score",))
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["weight"] = frame.apply(_row_weight, axis=1)
    frame["weighted_value"] = frame["sentiment_score"] * frame["weight"]
    grouped = frame.groupby("source", as_index=False).agg(
        unweighted_score=("sentiment_score", "mean"),
        weighted_value=("weighted_value", "sum"),
        total_weight=("weight", "sum"),
        record_count=("analysis_id", "count"),
    )
    grouped["weighted_score"] = grouped["weighted_value"] / grouped["total_weight"]
    return grouped[list(columns)]


def exchange_comparison(analysis_rows: pd.DataFrame) -> pd.DataFrame:
    columns = ("exchange", "analysis_rows", "weighted_sentiment_score")
    if analysis_rows.empty:
        return pd.DataFrame(columns=columns)
    frame = analysis_rows.copy()
    frame["sentiment_score"] = pd.to_numeric(
        frame["sentiment_score"],
        errors="coerce",
    )
    frame = frame.dropna(subset=("sentiment_score",))
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["weight"] = frame.apply(_row_weight, axis=1)
    frame["weighted_value"] = frame["sentiment_score"] * frame["weight"]
    grouped = frame.groupby("exchange", as_index=False).agg(
        weighted_value=("weighted_value", "sum"),
        total_weight=("weight", "sum"),
        analysis_rows=("analysis_id", "count"),
    )
    grouped["weighted_sentiment_score"] = (
        grouped["weighted_value"] / grouped["total_weight"]
    )
    return grouped[list(columns)]


def rank_assets(
    asset_metrics: pd.DataFrame,
    metric: str,
    *,
    ascending: bool = False,
    top_n: int = 5,
    require_positive: bool = False,
    require_negative: bool = False,
) -> pd.DataFrame:
    columns = ("ticker", "name", metric)
    if (
        asset_metrics.empty
        or metric not in asset_metrics.columns
        or top_n < 1
    ):
        return pd.DataFrame(columns=columns)
    ranked = asset_metrics.dropna(subset=(metric,)).copy()
    ranked[metric] = pd.to_numeric(ranked[metric], errors="coerce")
    ranked = ranked.dropna(subset=(metric,))
    if require_positive:
        ranked = ranked[ranked[metric] > 0]
    if require_negative:
        ranked = ranked[ranked[metric] < 0]
    return ranked.sort_values(
        [metric, "ticker"],
        ascending=(ascending, True),
    )[list(columns)].head(top_n).reset_index(drop=True)


def dashboard_rankings(asset_metrics: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "mentions": rank_assets(asset_metrics, "social_mentions"),
        "positive_sentiment": rank_assets(
            asset_metrics,
            "sentiment_score",
            require_positive=True,
        ),
        "negative_sentiment": rank_assets(
            asset_metrics,
            "sentiment_score",
            ascending=True,
            require_negative=True,
        ),
        "bullish": rank_assets(asset_metrics, "bullish_count"),
        "bearish": rank_assets(asset_metrics, "bearish_count"),
    }
