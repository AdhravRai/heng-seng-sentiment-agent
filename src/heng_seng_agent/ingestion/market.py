from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Callable

import pandas as pd
import exchange_calendars as xc

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.domain.models import Asset, MarketObservation, RawPayload, SourceRun, SourceStatus
from heng_seng_agent.ingestion.repository import IngestionRepository


@dataclass(frozen=True)
class MarketIngestionResult:
    status: SourceStatus
    records_collected: int
    records_inserted: int
    assets_attempted: int
    assets_succeeded: int
    assets_failed: int
    errors: tuple[str, ...] = ()


class YFinanceMarketProvider:
    def __init__(
        self,
        *,
        retries: int = 3,
        retry_delay_seconds: float = 1.0,
        history_factory: Callable[[str, date, date], pd.DataFrame] | None = None,
    ) -> None:
        self.retries = retries
        self.retry_delay_seconds = retry_delay_seconds
        self.history_factory = history_factory

    def fetch_history(
        self,
        provider_symbol: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        def fetch() -> pd.DataFrame:
            if self.history_factory is not None:
                result = self.history_factory(provider_symbol, start_date, end_date)
                if isinstance(result, pd.DataFrame):
                    return result
                raise TypeError("history_factory must return a pandas DataFrame")

            import yfinance as yf

            ticker = yf.Ticker(provider_symbol)
            return ticker.history(
                start=start_date.isoformat(),
                end=(end_date + timedelta(days=1)).isoformat(),
                auto_adjust=False,
                actions=False,
            )

        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                frame = fetch()
                if not isinstance(frame, pd.DataFrame):
                    raise TypeError("yfinance response is not a pandas DataFrame")
                return frame
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_delay_seconds * (2**attempt))
        raise RuntimeError(f"yfinance failed for {provider_symbol}: {last_error}") from last_error


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("Datetime must include timezone information")
    return value.astimezone(timezone.utc)


def normalize_market_frame(
    asset: Asset,
    frame: pd.DataFrame,
    retrieved_at: datetime,
    *,
    start_date: date,
    end_date: date,
) -> list[MarketObservation]:
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    retrieved_at_utc = _utc(retrieved_at)
    if frame.empty:
        return []

    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")

    observations: list[MarketObservation] = []
    calendar_schedule = xc.get_calendar(asset.exchange_calendar).schedule
    for index, row in frame.iterrows():
        timestamp = pd.Timestamp(index)
        if timestamp.tzinfo is None:
            session_date = timestamp.date()
        else:
            session_date = timestamp.tz_convert(asset.timezone).date()

        if session_date < start_date or session_date > end_date:
            continue

        session_timestamp = pd.Timestamp(session_date)
        if session_timestamp not in calendar_schedule.index:
            continue
        session_close_utc = _utc(
            calendar_schedule.loc[session_timestamp, "close"].to_pydatetime()
        )
        if session_close_utc > retrieved_at_utc:
            continue

        values = {
            name: row.get(name)
            for name in ("Open", "High", "Low", "Close", "Adj Close", "Volume")
        }
        if any(pd.isna(values[name]) for name in ("Open", "High", "Low", "Close")):
            continue

        ohlc = [float(values[name]) for name in ("Open", "High", "Low", "Close")]
        if any(not math.isfinite(value) or value <= 0 for value in ohlc):
            raise ValueError(f"Invalid OHLCV values for {asset.ticker} on {session_date}")

        volume_value = values["Volume"]
        if pd.isna(volume_value):
            continue
        volume = int(volume_value)
        if volume < 0:
            raise ValueError(f"Invalid negative volume for {asset.ticker} on {session_date}")

        adjusted_value = values["Adj Close"]
        adjusted_close = None if pd.isna(adjusted_value) else float(adjusted_value)
        if adjusted_close is not None and (not math.isfinite(adjusted_close) or adjusted_close <= 0):
            raise ValueError(f"Invalid adjusted close for {asset.ticker} on {session_date}")

        canonical = json.dumps(
            {
                "session": session_date.isoformat(),
                "open": ohlc[0],
                "high": ohlc[1],
                "low": ohlc[2],
                "close": ohlc[3],
                "adjusted_close": adjusted_close,
                "volume": volume,
            },
            sort_keys=True,
        )
        observations.append(
            MarketObservation(
                ticker=asset.ticker,
                exchange=asset.exchange,
                provider_symbol=asset.provider_symbol,
                source="yfinance",
                session_date=session_date,
                session_close_utc=session_close_utc,
                open=ohlc[0],
                high=ohlc[1],
                low=ohlc[2],
                close=ohlc[3],
                adjusted_close=adjusted_close,
                volume=volume,
                currency=asset.currency,
                retrieved_at_utc=retrieved_at,
                provider_payload_hash=hashlib.sha256(canonical.encode()).hexdigest(),
            )
        )
    return observations


def _missing_sessions(
    connection: sqlite3.Connection,
    asset: Asset,
    start_date: date,
    end_date: date,
) -> list[date]:
    schedule = xc.get_calendar(asset.exchange_calendar).schedule
    first_available = schedule.index.min().date()
    last_available = schedule.index.max().date()
    if start_date < first_available or end_date > last_available:
        raise ValueError(
            f"{asset.exchange_calendar} calendar covers {first_available} through "
            f"{last_available}, not {start_date} through {end_date}"
        )

    sessions = schedule.loc[
        (schedule.index >= pd.Timestamp(start_date))
        & (schedule.index <= pd.Timestamp(end_date))
    ].index
    official_closes = {
        session.date(): _utc(schedule.loc[session, "close"].to_pydatetime())
        for session in sessions
    }
    present: set[date] = set()
    for row in connection.execute(
        """
        SELECT session_date, session_close_utc, retrieved_at_utc
        FROM market_observations
        WHERE ticker = ? AND source = 'yfinance'
            AND session_date BETWEEN ? AND ?
        """,
        (asset.ticker, start_date.isoformat(), end_date.isoformat()),
    ):
        session_date = date.fromisoformat(row["session_date"])
        try:
            stored_close = _utc(datetime.fromisoformat(row["session_close_utc"]))
            retrieved_at = _utc(datetime.fromisoformat(row["retrieved_at_utc"]))
        except (TypeError, ValueError):
            continue
        official_close = official_closes.get(session_date)
        if (
            official_close is not None
            and stored_close == official_close
            and official_close <= retrieved_at
        ):
            present.add(session_date)
    return [session.date() for session in sessions if session.date() not in present]


def ingest_market(
    connection: sqlite3.Connection,
    *,
    lookback_days: int = 365,
    end_date: date | None = None,
    provider: YFinanceMarketProvider | None = None,
    clock: Callable[[], datetime] | None = None,
) -> MarketIngestionResult:
    provider = provider or YFinanceMarketProvider()
    repository = IngestionRepository(connection)
    clock = clock or (lambda: datetime.now(timezone.utc))
    ingestion_started_at = _utc(clock())
    end_date = end_date or ingestion_started_at.date()
    default_start = end_date - timedelta(days=lookback_days)
    successes = 0
    failures: list[str] = []
    collected = 0
    inserted = 0

    try:
        connection.execute("BEGIN")
        for asset in ASSETS:
            run = SourceRun(
                source="yfinance",
                ticker=asset.ticker,
                status=SourceStatus.AVAILABLE,
                started_at_utc=ingestion_started_at,
            )
            try:
                missing_sessions = _missing_sessions(
                    connection,
                    asset,
                    default_start,
                    end_date,
                )
                if not missing_sessions:
                    successes += 1
                    run.completed_at_utc = _utc(clock())
                    repository.start_run(run)
                    continue

                frame = provider.fetch_history(
                    asset.provider_symbol,
                    missing_sessions[0],
                    end_date,
                )
                retrieved_at = _utc(clock())
                observations = normalize_market_frame(
                    asset,
                    frame,
                    retrieved_at,
                    start_date=missing_sessions[0],
                    end_date=end_date,
                )
                missing_session_set = set(missing_sessions)
                observations = [
                    observation
                    for observation in observations
                    if observation.session_date in missing_session_set
                ]
                collected += len(observations)

                frame_payload = json.loads(
                    frame.to_json(orient="table", date_format="iso")
                )
                provider_payload = {
                    "ticker": asset.ticker,
                    "provider_symbol": asset.provider_symbol,
                    "data": frame_payload,
                }
                payload_hash = hashlib.sha256(
                    json.dumps(provider_payload, sort_keys=True).encode()
                ).hexdigest()
                repository.record_raw_payload(
                    RawPayload(
                        source="yfinance",
                        payload_hash=payload_hash,
                        payload=provider_payload,
                        collected_at_utc=retrieved_at,
                    )
                )
                inserted += repository.persist_market_observations(observations, run.run_id)
                successes += 1
                run.status = SourceStatus.AVAILABLE
                run.completed_at_utc = _utc(clock())
                run.records_collected = len(observations)
                repository.start_run(run)
            except Exception as exc:
                run.status = SourceStatus.ERROR
                run.completed_at_utc = _utc(clock())
                run.error_message = str(exc)[:2000]
                repository.start_run(run)
                failures.append(f"{asset.ticker}: {exc}")
        connection.commit()
    except Exception:
        connection.rollback()
        raise

    status = (
        SourceStatus.AVAILABLE if not failures
        else SourceStatus.PARTIAL if successes
        else SourceStatus.ERROR
    )
    return MarketIngestionResult(
        status=status,
        records_collected=collected,
        records_inserted=inserted,
        assets_attempted=len(ASSETS),
        assets_succeeded=successes,
        assets_failed=len(failures),
        errors=tuple(failures),
    )
