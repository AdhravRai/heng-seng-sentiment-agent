from __future__ import annotations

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
    AVAILABLE = "available"
    NOT_CONFIGURED = "not_configured"
    DISABLED = "disabled"
    RESTRICTED = "restricted"
    ERROR = "error"
    PARTIAL = "partial"
    NOT_COLLECTED = "not_collected"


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
    ticker: str = Field(min_length=1, max_length=32)
    asset_name: str = Field(min_length=1, max_length=200)
    source: str = Field(min_length=1, max_length=100)
    author_identifier: str | None = Field(default=None, max_length=300)
    text: str = Field(min_length=1)
    published_at_utc: datetime
    collected_at_utc: datetime
    likes: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)
    reposts: int = Field(default=0, ge=0)
    views: int = Field(default=0, ge=0)
    follower_count: int | None = Field(default=None, ge=0)
    original_url: str = Field(min_length=1, max_length=2000)
    provider_payload_hash: str = Field(min_length=16, max_length=128)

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
