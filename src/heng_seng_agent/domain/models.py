from __future__ import annotations

import math
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("Datetime must include timezone information")
    return value.astimezone(timezone.utc)


class Exchange(str, Enum):
    HKEX = "HKEX"
    KRX = "KRX"


class SourceStatus(str, Enum):
    RUNNING = "running"
    AVAILABLE = "available"
    NOT_CONFIGURED = "not_configured"
    DISABLED = "disabled"
    RESTRICTED = "restricted"
    ERROR = "error"
    PARTIAL = "partial"
    NOT_COLLECTED = "not_collected"


class FinancialSentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class MarketDirection(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class TradingStance(str, Enum):
    LONG = "long"
    SHORT = "short"
    HOLD = "hold"
    AVOID = "avoid"


class AnalysisRecordType(str, Enum):
    SOCIAL = "social"
    NEWS = "news"


class PredictionEvaluationStatus(str, Enum):
    AVAILABLE = "available"
    INSUFFICIENT_TRAINING = "insufficient_training"
    INSUFFICIENT_EVALUATION = "insufficient_evaluation"


class PricePredictionStatus(str, Enum):
    AVAILABLE = "available"
    BASELINE_ONLY_INSUFFICIENT_HISTORY = "baseline_only_insufficient_history"
    MISSING_MARKET_DATA = "missing_market_data"
    CALENDAR_UNAVAILABLE = "calendar_unavailable"
    INVALID_MODEL_OUTPUT = "invalid_model_output"


class Asset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ticker: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1, max_length=200)
    exchange: Exchange
    exchange_calendar: str = Field(pattern=r"^(XHKG|XKRX)$")
    timezone: str = Field(pattern=r"^(Asia/Hong_Kong|Asia/Seoul)$")
    currency: str = Field(pattern=r"^(HKD|KRW)$")
    provider_symbol: str = Field(min_length=1, max_length=32)
    discussion_code: str | None = Field(default=None, max_length=32)

    @field_validator("ticker", "provider_symbol", "discussion_code")
    @classmethod
    def validate_no_blank_strings(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Value must not be blank")
        return value

    @model_validator(mode="after")
    def validate_exchange_consistency(self) -> "Asset":
        expected = {
            Exchange.HKEX: ("XHKG", "Asia/Hong_Kong", "HKD"),
            Exchange.KRX: ("XKRX", "Asia/Seoul", "KRW"),
        }
        calendar, timezone_name, currency = expected[self.exchange]
        if self.exchange_calendar != calendar:
            raise ValueError(f"{self.exchange.value} requires calendar {calendar}")
        if self.timezone != timezone_name:
            raise ValueError(f"{self.exchange.value} requires timezone {timezone_name}")
        if self.currency != currency:
            raise ValueError(f"{self.exchange.value} requires currency {currency}")
        return self


class SourceRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: UUID = Field(default_factory=uuid4)
    source: str = Field(min_length=1, max_length=100)
    ticker: str | None = Field(default=None, max_length=32)
    status: SourceStatus
    started_at_utc: datetime
    completed_at_utc: datetime | None = None
    records_collected: int = Field(default=0, ge=0)
    error_message: str | None = Field(default=None, max_length=2000)
    provider_run_id: str | None = Field(default=None, max_length=200)

    @field_validator("started_at_utc", "completed_at_utc")
    @classmethod
    def require_utc(cls, value: datetime | None) -> datetime | None:
        return as_utc(value) if value is not None else None

    @field_validator("completed_at_utc")
    @classmethod
    def validate_completion_time(cls, value: datetime | None) -> datetime | None:
        return value

    @model_validator(mode="after")
    def validate_run_times(self) -> "SourceRun":
        if (
            self.completed_at_utc is not None
            and self.completed_at_utc < self.started_at_utc
        ):
            raise ValueError("completed_at_utc must not be before started_at_utc")
        return self


class SocialPost(BaseModel):
    model_config = ConfigDict(extra="forbid")

    post_id: str = Field(min_length=1, max_length=300)
    source_post_id: str | None = Field(default=None, max_length=300)
    ticker: str = Field(min_length=1, max_length=32)
    asset_name: str = Field(min_length=1, max_length=200)
    source: str = Field(min_length=1, max_length=100)
    author_identifier: str | None = Field(default=None, max_length=300)
    author_name: str | None = Field(default=None, max_length=300)
    title: str | None = Field(default=None, max_length=1000)
    text: str = Field(min_length=1)
    published_at_utc: datetime
    published_at_original: str | None = Field(default=None, max_length=100)
    source_timezone: str | None = Field(default=None, max_length=100)
    collected_at_utc: datetime
    likes: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)
    reposts: int = Field(default=0, ge=0)
    views: int = Field(default=0, ge=0)
    follower_count: int | None = Field(default=None, ge=0)
    dislikes: int | None = Field(default=None, ge=0)
    reactions: dict[str, int] | None = None
    original_url: str = Field(min_length=1, max_length=2000)
    provider_payload_hash: str = Field(min_length=16, max_length=128)
    provider_run_id: str | None = Field(default=None, max_length=200)
    source_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("published_at_utc", "collected_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        return as_utc(value)


class NewsArticle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(min_length=1, max_length=300)
    ticker: str = Field(min_length=1, max_length=32)
    headline: str = Field(min_length=1, max_length=1000)
    published_at_utc: datetime
    collected_at_utc: datetime
    source: str = Field(min_length=1, max_length=300)
    original_url: str = Field(min_length=1, max_length=2000)
    canonical_url: str = Field(min_length=1, max_length=2000)
    article_text: str | None = Field(default=None)
    summary: str | None = Field(default=None)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    provider_payload_hash: str = Field(min_length=16, max_length=128)

    @field_validator("published_at_utc", "collected_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        return as_utc(value)


class RawPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload_id: UUID = Field(default_factory=uuid4)
    source: str = Field(min_length=1, max_length=100)
    payload_hash: str = Field(min_length=16, max_length=128)
    payload: dict[str, Any]
    collected_at_utc: datetime

    @field_validator("collected_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        return as_utc(value)


class MarketObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(min_length=1, max_length=32)
    exchange: Exchange
    provider_symbol: str = Field(min_length=1, max_length=32)
    source: str = Field(default="yfinance", min_length=1, max_length=100)
    session_date: date
    session_close_utc: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    adjusted_close: float | None = Field(default=None, gt=0)
    volume: int = Field(ge=0)
    currency: str = Field(min_length=3, max_length=8)
    retrieved_at_utc: datetime
    provider_payload_hash: str = Field(min_length=16, max_length=128)

    @field_validator("session_close_utc", "retrieved_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        return as_utc(value)

    @model_validator(mode="after")
    def validate_ohlcv(self) -> "MarketObservation":
        if self.high < max(self.open, self.close):
            raise ValueError("high must be at least open and close")
        if self.low > min(self.open, self.close):
            raise ValueError("low must be at most open and close")
        return self


class SentimentPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: FinancialSentimentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=-1.0, le=1.0)
    model_name: str = Field(min_length=1, max_length=100)


class FinancialIntelligence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    direction: MarketDirection
    direction_confidence: float = Field(ge=0.0, le=1.0)
    trading_stance: TradingStance | None = None
    stance_evidence: str | None = None
    support_level: float | None = Field(default=None, gt=0.0)
    support_currency: str | None = Field(default=None, min_length=3, max_length=8)
    support_evidence: str | None = None
    resistance_level: float | None = Field(default=None, gt=0.0)
    resistance_currency: str | None = Field(default=None, min_length=3, max_length=8)
    resistance_evidence: str | None = None
    extraction_confidence: float = Field(ge=0.0, le=1.0)


class FinancialAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis_id: str = Field(min_length=16, max_length=128)
    record_type: AnalysisRecordType
    source_id: str = Field(min_length=1, max_length=300)
    ticker: str = Field(min_length=1, max_length=32)
    exchange: Exchange
    source: str = Field(min_length=1, max_length=100)
    published_at_utc: datetime
    analyzed_at_utc: datetime
    input_hash: str = Field(min_length=16, max_length=128)
    sentiment_label: FinancialSentimentLabel
    sentiment_confidence: float = Field(ge=0.0, le=1.0)
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    direction: MarketDirection
    direction_confidence: float = Field(ge=0.0, le=1.0)
    trading_stance: TradingStance | None = None
    stance_evidence: str | None = None
    support_level: float | None = Field(default=None, gt=0.0)
    support_currency: str | None = Field(default=None, min_length=3, max_length=8)
    support_evidence: str | None = None
    resistance_level: float | None = Field(default=None, gt=0.0)
    resistance_currency: str | None = Field(default=None, min_length=3, max_length=8)
    resistance_evidence: str | None = None
    evidence_text: str = Field(min_length=1)
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    model_name: str = Field(min_length=1, max_length=100)

    @field_validator("published_at_utc", "analyzed_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        return as_utc(value)

    @model_validator(mode="after")
    def validate_explicit_evidence(self) -> "FinancialAnalysis":
        if self.trading_stance is not None and not self.stance_evidence:
            raise ValueError("trading_stance requires explicit source evidence")
        if self.support_level is not None and not self.support_evidence:
            raise ValueError("support_level requires explicit source evidence")
        if self.resistance_level is not None and not self.resistance_evidence:
            raise ValueError("resistance_level requires explicit source evidence")
        return self


class DailySentimentAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ticker: str = Field(min_length=1, max_length=32)
    exchange: Exchange
    source: str = Field(min_length=1, max_length=100)
    analysis_date: date
    record_count: int = Field(ge=1)
    sentiment_label: FinancialSentimentLabel
    average_sentiment_score: float = Field(ge=-1.0, le=1.0)
    average_confidence: float = Field(ge=0.0, le=1.0)
    total_weight: float = Field(gt=0.0)


class PredictionEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=100)
    ticker: str = Field(min_length=1, max_length=32)
    feature_set: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=100)
    status: PredictionEvaluationStatus
    available_samples: int = Field(ge=0)
    evaluation_samples: int = Field(ge=0)
    mae: float | None = Field(default=None, ge=0.0)
    rmse: float | None = Field(default=None, ge=0.0)
    r2: float | None = None
    directional_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    directional_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    selection_samples: int = Field(default=0, ge=0)
    selection_mae: float | None = Field(default=None, ge=0.0)
    selection_rmse: float | None = Field(default=None, ge=0.0)
    error_message: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def validate_metrics(self) -> "PredictionEvaluation":
        if self.status == PredictionEvaluationStatus.AVAILABLE:
            if (
                self.mae is None
                or self.rmse is None
                or self.directional_coverage is None
                or self.selection_mae is None
                or self.selection_rmse is None
            ):
                raise ValueError(
                    "Available evaluations require test and validation metrics"
                )
            if self.evaluation_samples < 1:
                raise ValueError("Available evaluations require test observations")
            if self.selection_samples < 1:
                raise ValueError("Available evaluations require validation observations")
            if self.directional_coverage == 0 and self.directional_accuracy is not None:
                raise ValueError(
                    "Directional accuracy must be null when no predictions are directional"
                )
            if self.directional_coverage > 0 and self.directional_accuracy is None:
                raise ValueError(
                    "Directional accuracy is required when directional forecasts exist"
                )
        elif any(
            metric is not None
            for metric in (
                self.mae,
                self.rmse,
                self.r2,
                self.directional_accuracy,
                self.directional_coverage,
            )
        ):
            raise ValueError("Insufficient evaluations must not contain test metrics")
        if (self.selection_mae is None) != (self.selection_rmse is None):
            raise ValueError("Validation MAE and RMSE must be present together")
        if self.selection_mae is not None and self.selection_samples < 1:
            raise ValueError("Validation metrics require validation observations")
        return self


class PricePrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=100)
    ticker: str = Field(min_length=1, max_length=32)
    status: PricePredictionStatus
    last_session_date: date | None = None
    prediction_session_date: date | None = None
    last_observed_price: float | None = Field(default=None, gt=0.0)
    predicted_return: float | None = Field(default=None, gt=-1.0)
    predicted_next_price: float | None = Field(default=None, gt=0.0)
    predicted_direction: MarketDirection | None = None
    model_used: str | None = Field(default=None, max_length=100)
    feature_set: str | None = Field(default=None, max_length=100)
    prediction_timestamp_utc: datetime
    data_cutoff_timestamp_utc: datetime
    evaluation_mae: float | None = Field(default=None, ge=0.0)
    evaluation_rmse: float | None = Field(default=None, ge=0.0)
    evaluation_r2: float | None = None
    evaluation_directional_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    evaluation_directional_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    evaluation_samples: int = Field(default=0, ge=0)
    message: str | None = Field(default=None, max_length=2000)

    @field_validator("prediction_timestamp_utc", "data_cutoff_timestamp_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        return as_utc(value)

    @model_validator(mode="after")
    def validate_prediction_values(self) -> "PricePrediction":
        if self.predicted_next_price is not None:
            if (
                self.last_observed_price is None
                or self.predicted_return is None
                or self.model_used is None
                or self.prediction_session_date is None
            ):
                raise ValueError("A predicted price requires its price, return, model, and session")
            expected = self.last_observed_price * (1.0 + self.predicted_return)
            if not math.isclose(
                expected,
                self.predicted_next_price,
                rel_tol=1e-9,
                abs_tol=1e-8,
            ):
                raise ValueError("Predicted price must equal last price times one plus return")
        return self
