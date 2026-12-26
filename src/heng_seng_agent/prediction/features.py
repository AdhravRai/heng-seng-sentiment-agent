from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import exchange_calendars as xc
import numpy as np
import pandas as pd

from heng_seng_agent.analysis import engagement_weight
from heng_seng_agent.domain.models import Asset


TARGET_COLUMN = "target_next_return"
TARGET_SESSION_COLUMN = "target_session_date"
PREDICTION_TIMESTAMP_COLUMN = "prediction_timestamp_utc"
SENTIMENT_LOOKBACK_DAYS = 10

MARKET_FEATURES = (
    "return_1",
    "return_5",
    "return_20",
    "ma_gap_5",
    "ma_gap_20",
    "volatility_5",
    "volatility_20",
    "volume_change_1",
    "rsi_14",
)
SOCIAL_FEATURES = (
    "social_mention_count_10d",
    "social_sentiment_mean_10d",
    "engagement_weighted_sentiment_10d",
)
NEWS_FEATURES = ("news_sentiment_mean_10d",)
FEATURE_SETS = {
    "market_only": MARKET_FEATURES,
    "market_social": MARKET_FEATURES + SOCIAL_FEATURES,
    "market_social_news": MARKET_FEATURES + SOCIAL_FEATURES + NEWS_FEATURES,
}
FEATURE_DEFINITIONS = {
    "return_1": "Unadjusted Close return over the previous exchange session.",
    "return_5": "Unadjusted Close return over the previous five exchange sessions.",
    "return_20": "Unadjusted Close return over the previous twenty exchange sessions.",
    "ma_gap_5": "Current unadjusted Close divided by its five-session mean, minus one.",
    "ma_gap_20": "Current unadjusted Close divided by its twenty-session mean, minus one.",
    "volatility_5": "Population standard deviation of the previous five one-session returns.",
    "volatility_20": "Population standard deviation of the previous twenty one-session returns.",
    "volume_change_1": (
        "Difference in log1p volume from the previous exchange session; finite "
        "when a reported volume is zero."
    ),
    "rsi_14": "14-period RSI calculated with Wilder smoothing and a 14-change SMA seed.",
    "social_mention_count_10d": (
        "Distinct stored social posts published and collected in the preceding ten "
        "calendar days; missing coverage stays null."
    ),
    "social_sentiment_mean_10d": (
        "Mean persisted social sentiment with publication, collection, and analysis "
        "timestamps no later than the prediction cutoff."
    ),
    "engagement_weighted_sentiment_10d": (
        "Social sentiment weighted by the existing capped engagement_weight function."
    ),
    "news_sentiment_mean_10d": (
        "Exa news sentiment weighted by stored relevance score within the preceding "
        "ten calendar days."
    ),
}


@dataclass(frozen=True)
class FeatureBuildResult:
    frame: pd.DataFrame
    rejected_market_rows: int


def _aware_utc(value: Any) -> datetime | None:
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(timezone.utc)


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def calculate_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    if period < 1:
        raise ValueError("RSI period must be at least one")

    values = pd.to_numeric(close, errors="coerce").astype(float)
    values = values.where(np.isfinite(values) & (values > 0))
    changes = values.diff().to_numpy()
    result = np.full(len(values), np.nan, dtype=float)
    gains: list[float] = []
    losses: list[float] = []
    average_gain: float | None = None
    average_loss: float | None = None

    for index in range(1, len(values)):
        change = changes[index]
        if not math.isfinite(change):
            gains.clear()
            losses.clear()
            average_gain = None
            average_loss = None
            continue

        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if average_gain is None or average_loss is None:
            gains.append(gain)
            losses.append(loss)
            if len(gains) < period:
                continue
            average_gain = math.fsum(gains) / period
            average_loss = math.fsum(losses) / period
        else:
            average_gain = ((average_gain * (period - 1)) + gain) / period
            average_loss = ((average_loss * (period - 1)) + loss) / period

        if average_loss == 0:
            result[index] = 50.0 if average_gain == 0 else 100.0
        else:
            relative_strength = average_gain / average_loss
            result[index] = 100.0 - (100.0 / (1.0 + relative_strength))

    return pd.Series(result, index=close.index, name=f"rsi_{period}")


def build_market_features(market: pd.DataFrame) -> pd.DataFrame:
    """Calculate backward-looking indicators without filling missing sessions."""
    close = pd.to_numeric(market["close"], errors="coerce").astype(float)
    volume = pd.to_numeric(market["volume"], errors="coerce").astype(float)
    close = close.where(np.isfinite(close) & (close > 0))
    volume = volume.where(np.isfinite(volume) & (volume >= 0))
    returns = close.pct_change(fill_method=None)

    def windowed_return(period: int) -> pd.Series:
        result = close / close.shift(period) - 1.0
        complete = close.rolling(period + 1, min_periods=period + 1).count()
        return result.where(complete == period + 1)

    features = pd.DataFrame(index=market.index)
    features["return_1"] = returns
    features["return_5"] = windowed_return(5)
    features["return_20"] = windowed_return(20)
    features["ma_gap_5"] = close / close.rolling(5, min_periods=5).mean() - 1.0
    features["ma_gap_20"] = close / close.rolling(20, min_periods=20).mean() - 1.0
    features["volatility_5"] = returns.rolling(5, min_periods=5).std(ddof=0)
    features["volatility_20"] = returns.rolling(20, min_periods=20).std(ddof=0)
    log_volume = np.log1p(volume)
    features["volume_change_1"] = log_volume.diff()
    features["rsi_14"] = calculate_rsi_wilder(close, period=14)
    return features.replace([np.inf, -np.inf], np.nan)


def _prepared_times(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    prepared = frame.copy()
    for column in columns:
        if column in prepared:
            prepared[column] = [
                _aware_utc(value)
                for value in prepared[column].tolist()
            ]
        else:
            prepared[column] = None
    return prepared


def _prepared_analysis_times(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    if (
        "source_published_at_utc" not in prepared
        and "published_at_utc" in prepared
    ):
        prepared["source_published_at_utc"] = prepared["published_at_utc"]
    return _prepared_times(
        prepared,
        (
            "published_at_utc",
            "source_published_at_utc",
            "source_collected_at_utc",
            "analyzed_at_utc",
        ),
    )


def _engagement_values(row: pd.Series) -> tuple[int | None, ...]:
    values: list[int | None] = []
    for column in ("views", "likes", "comments", "reposts"):
        value = _finite_number(row.get(column))
        values.append(int(value) if value is not None and value >= 0 else None)
    return tuple(values)


def _sentiment_features(
    ticker: str,
    cutoff: datetime,
    social_posts: pd.DataFrame,
    analyses: pd.DataFrame,
) -> dict[str, float]:
    for column in ("ticker", "source_id"):
        if column not in social_posts:
            social_posts[column] = pd.Series(index=social_posts.index, dtype=object)
    for column in ("ticker", "source_id", "record_type"):
        if column not in analyses:
            analyses[column] = pd.Series(index=analyses.index, dtype=object)
    if "source_published_at_utc" not in analyses:
        analyses["source_published_at_utc"] = analyses.get(
            "published_at_utc",
            pd.Series(index=analyses.index, dtype=object),
        )
    start = cutoff - timedelta(days=SENTIMENT_LOOKBACK_DAYS)
    posts = social_posts[
        (social_posts["ticker"] == ticker)
        & social_posts["published_at_utc"].map(
            lambda value: value is not None and start <= value <= cutoff
        )
        & social_posts["collected_at_utc"].map(
            lambda value: value is not None and value <= cutoff
        )
    ]
    mention_count = (
        float(posts["source_id"].nunique())
        if not posts.empty
        else float("nan")
    )

    available_analyses = analyses[
        (analyses["ticker"] == ticker)
        & analyses["published_at_utc"].map(
            lambda value: value is not None and start <= value <= cutoff
        )
        & analyses["source_published_at_utc"].map(
            lambda value: value is not None and start <= value <= cutoff
        )
        & analyses["source_collected_at_utc"].map(
            lambda value: value is not None and value <= cutoff
        )
        & analyses["analyzed_at_utc"].map(
            lambda value: value is not None and value <= cutoff
        )
    ].drop_duplicates(subset=("record_type", "source_id"))

    social = available_analyses[available_analyses["record_type"] == "social"]
    social_scores = [
        (_finite_number(row.get("sentiment_score")), _engagement_values(row))
        for _, row in social.iterrows()
    ]
    social_scores = [
        (score, engagement)
        for score, engagement in social_scores
        if score is not None
    ]
    if social_scores:
        social_mean = math.fsum(score for score, _ in social_scores) / len(social_scores)
        weights = [
            engagement_weight(*engagement)
            for _, engagement in social_scores
        ]
        total_weight = math.fsum(weights)
        engagement_mean = math.fsum(
            score * weight
            for (score, _), weight in zip(social_scores, weights)
        ) / total_weight
    else:
        social_mean = engagement_mean = float("nan")

    news = available_analyses[available_analyses["record_type"] == "news"]
    news_values: list[tuple[float, float]] = []
    for _, row in news.iterrows():
        score = _finite_number(row.get("sentiment_score"))
        relevance = _finite_number(row.get("relevance_score"))
        if score is not None and relevance is not None and relevance > 0:
            news_values.append((score, relevance))
    if news_values:
        relevance_total = math.fsum(weight for _, weight in news_values)
        news_mean = math.fsum(
            score * weight for score, weight in news_values
        ) / relevance_total
    else:
        news_mean = float("nan")

    return {
        "social_mention_count_10d": mention_count,
        "social_sentiment_mean_10d": social_mean,
        "engagement_weighted_sentiment_10d": engagement_mean,
        "news_sentiment_mean_10d": news_mean,
    }


def sentiment_features_for_cutoff(
    ticker: str,
    cutoff: datetime,
    social_posts: pd.DataFrame,
    analyses: pd.DataFrame,
) -> dict[str, float]:
    cutoff_utc = _aware_utc(cutoff)
    if cutoff_utc is None:
        raise ValueError("Prediction cutoff must be timezone-aware")
    prepared_posts = _prepared_times(
        social_posts,
        ("published_at_utc", "collected_at_utc"),
    )
    prepared_analyses = _prepared_analysis_times(analyses)
    return _sentiment_features(
        ticker,
        cutoff_utc,
        prepared_posts,
        prepared_analyses,
    )


def _valid_market_observations(
    asset: Asset,
    rows: pd.DataFrame,
    cutoff: datetime,
) -> tuple[dict[date, dict[str, Any]], int]:
    if "ticker" not in rows:
        return {}, 0
    candidates: list[tuple[date, datetime, datetime, float, float]] = []
    rejected = 0
    for _, row in rows[rows["ticker"] == asset.ticker].iterrows():
        if row.get("source") != "yfinance":
            continue
        try:
            session_date = date.fromisoformat(str(row.get("session_date")))
        except (TypeError, ValueError):
            rejected += 1
            continue
        session_close = _aware_utc(row.get("session_close_utc"))
        retrieved = _aware_utc(row.get("retrieved_at_utc"))
        close = _finite_number(row.get("close"))
        volume = _finite_number(row.get("volume"))
        if (
            session_close is None
            or retrieved is None
            or retrieved > cutoff
            or close is None
            or close <= 0
            or volume is None
            or volume < 0
            or not volume.is_integer()
        ):
            rejected += 1
            continue
        candidates.append(
            (session_date, session_close, retrieved, close, volume)
        )

    if not candidates:
        return {}, rejected

    calendar = xc.get_calendar(asset.exchange_calendar)
    schedule = calendar.schedule
    accepted: dict[date, dict[str, Any]] = {}
    by_date: dict[date, list[tuple[datetime, datetime, float, float]]] = {}
    for session_date, stored_close, retrieved, close, volume in candidates:
        try:
            session = pd.Timestamp(session_date)
            if session not in schedule.index:
                rejected += 1
                continue
            official_close = schedule.loc[session, "close"].to_pydatetime()
            official_close_utc = _aware_utc(official_close)
        except (KeyError, TypeError, ValueError, OverflowError):
            rejected += 1
            continue
        if (
            official_close_utc is None
            or stored_close != official_close_utc
            or retrieved < official_close_utc
        ):
            rejected += 1
            continue
        by_date.setdefault(session_date, []).append(
            (retrieved, official_close_utc, close, volume)
        )

    for session_date, observations in by_date.items():
        retrieved, official_close, close, volume = max(
            observations,
            key=lambda item: item[0],
        )
        accepted[session_date] = {
            "close": close,
            "volume": volume,
            "retrieved_at_utc": retrieved,
            "session_close_utc": official_close,
        }
    return accepted, rejected


def _empty_feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=(
            "session_date",
            "close",
            "volume",
            "session_close_utc",
            PREDICTION_TIMESTAMP_COLUMN,
            TARGET_SESSION_COLUMN,
            TARGET_COLUMN,
            *MARKET_FEATURES,
            *SOCIAL_FEATURES,
            *NEWS_FEATURES,
        )
    )


def build_asset_feature_frame(
    asset: Asset,
    market_rows: pd.DataFrame,
    social_posts: pd.DataFrame,
    analyses: pd.DataFrame,
    *,
    data_cutoff_utc: datetime,
) -> FeatureBuildResult:
    cutoff = _aware_utc(data_cutoff_utc)
    if cutoff is None:
        raise ValueError("Data cutoff must be timezone-aware")
    valid_market, rejected = _valid_market_observations(
        asset,
        market_rows,
        cutoff,
    )
    if not valid_market:
        return FeatureBuildResult(_empty_feature_frame(), rejected)

    first_date = min(valid_market)
    last_date = max(valid_market)
    calendar = xc.get_calendar(asset.exchange_calendar)
    sessions = calendar.sessions_in_range(
        pd.Timestamp(first_date),
        pd.Timestamp(last_date),
    )
    session_dates = [session.date() for session in sessions]
    if not session_dates:
        return FeatureBuildResult(_empty_feature_frame(), rejected)

    close_values = [valid_market.get(day, {}).get("close", np.nan) for day in session_dates]
    volume_values = [valid_market.get(day, {}).get("volume", np.nan) for day in session_dates]
    closes = pd.Series(close_values, index=session_dates, dtype=float, name="close")
    volumes = pd.Series(volume_values, index=session_dates, dtype=float, name="volume")
    market = pd.DataFrame({"close": closes, "volume": volumes})
    features = build_market_features(market)

    next_dates = [*session_dates[1:], None]
    target_returns = (closes.shift(-1) / closes) - 1.0
    frame = pd.DataFrame(
        {
            "session_date": session_dates,
            "close": close_values,
            "volume": volume_values,
            "session_close_utc": [
                valid_market.get(day, {}).get(
                    "session_close_utc",
                    _aware_utc(
                        calendar.schedule.loc[pd.Timestamp(day), "close"].to_pydatetime()
                    ),
                )
                for day in session_dates
            ],
            PREDICTION_TIMESTAMP_COLUMN: [
                _aware_utc(
                    calendar.schedule.loc[pd.Timestamp(day), "close"].to_pydatetime()
                )
                for day in session_dates
            ],
            TARGET_SESSION_COLUMN: next_dates,
            TARGET_COLUMN: target_returns.to_numpy(),
        }
    )
    for feature in MARKET_FEATURES:
        frame[feature] = features[feature].to_numpy()

    prepared_posts = _prepared_times(
        social_posts,
        ("published_at_utc", "collected_at_utc"),
    )
    prepared_analyses = _prepared_analysis_times(analyses)
    summaries = [
        _sentiment_features(asset.ticker, cutoff_at, prepared_posts, prepared_analyses)
        for cutoff_at in frame[PREDICTION_TIMESTAMP_COLUMN]
    ]
    for feature in (*SOCIAL_FEATURES, *NEWS_FEATURES):
        frame[feature] = [summary[feature] for summary in summaries]
    return FeatureBuildResult(frame, rejected)


def latest_features_as_of(
    asset: Asset,
    history: pd.DataFrame,
    social_posts: pd.DataFrame,
    analyses: pd.DataFrame,
    *,
    cutoff_utc: datetime,
) -> pd.Series | None:
    if history.empty:
        return None
    cutoff = _aware_utc(cutoff_utc)
    if cutoff is None:
        raise ValueError("Prediction cutoff must be timezone-aware")
    row = history.iloc[-1].copy()
    summary = sentiment_features_for_cutoff(
        asset.ticker,
        cutoff,
        social_posts,
        analyses,
    )
    for feature, value in summary.items():
        row[feature] = value
    row[PREDICTION_TIMESTAMP_COLUMN] = cutoff
    return row


def next_exchange_session(asset: Asset, session_date: date) -> date | None:
    calendar = xc.get_calendar(asset.exchange_calendar)
    try:
        next_session = calendar.next_session(pd.Timestamp(session_date))
    except (KeyError, ValueError, OverflowError):
        return None
    return next_session.date()
