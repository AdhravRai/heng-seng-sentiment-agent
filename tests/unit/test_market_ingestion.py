from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

import pandas as pd
import pytest
import exchange_calendars as xc

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.database.connection import initialize_database
from heng_seng_agent.domain.models import MarketObservation
from heng_seng_agent.ingestion.market import (
    YFinanceMarketProvider,
    _missing_sessions,
    ingest_market,
    normalize_market_frame,
)
from heng_seng_agent.ingestion.repository import (
    IngestionRepository,
    _market_observation_needs_replacement,
)


def test_market_response_normalization() -> None:
    asset = ASSETS[0]
    frame = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [105.0],
            "Low": [98.0],
            "Close": [104.0],
            "Adj Close": [103.5],
            "Volume": [1200],
        },
        index=pd.DatetimeIndex(["2026-01-05"], tz=asset.timezone),
    )
    observation = normalize_market_frame(
        asset,
        frame,
        datetime(2026, 1, 6, tzinfo=timezone.utc),
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 5),
    )[0]
    assert observation.ticker == "0700.HK"
    assert observation.session_date.isoformat() == "2026-01-05"
    assert observation.session_close_utc.utcoffset() == timedelta(0)
    assert observation.adjusted_close == 103.5


def test_invalid_ohlcv_is_rejected() -> None:
    frame = pd.DataFrame(
        {"Open": [100.0], "High": [99.0], "Low": [98.0], "Close": [101.0], "Volume": [10]},
        index=pd.DatetimeIndex(["2026-01-05"]),
    )
    with pytest.raises(ValueError, match="high"):
        normalize_market_frame(
            ASSETS[0],
            frame,
            datetime(2026, 1, 6, tzinfo=timezone.utc),
            start_date=date(2026, 1, 5),
            end_date=date(2026, 1, 5),
        )


def test_missing_values_are_not_fabricated() -> None:
    frame = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [None],
            "Low": [98.0],
            "Close": [104.0],
            "Volume": [1200],
        },
        index=pd.DatetimeIndex(["2026-01-05"]),
    )
    assert normalize_market_frame(
        ASSETS[0],
        frame,
        datetime(2026, 1, 6, tzinfo=timezone.utc),
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 5),
    ) == []


def test_database_persistence_and_incremental_ingestion(tmp_path) -> None:
    connection = initialize_database(tmp_path / "market.sqlite3")
    frame = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [105.0],
            "Low": [98.0],
            "Close": [104.0],
            "Volume": [1200],
        },
        index=pd.DatetimeIndex(["2026-01-05"]),
    )
    try:
        provider = YFinanceMarketProvider(
            history_factory=lambda _symbol, _start, _end: frame
        )
        first = ingest_market(
            connection,
            lookback_days=30,
            end_date=datetime(2026, 1, 6, tzinfo=timezone.utc).date(),
            provider=provider,
        )
        count = connection.execute("SELECT COUNT(*) FROM market_observations").fetchone()[0]
        second = ingest_market(
            connection,
            lookback_days=30,
            end_date=datetime(2026, 1, 6, tzinfo=timezone.utc).date(),
            provider=provider,
        )
        count_after = connection.execute("SELECT COUNT(*) FROM market_observations").fetchone()[0]
        assert first.assets_succeeded == 10
        assert count == 10
        assert second.records_inserted == 0
        assert count_after == count
    finally:
        connection.close()


def test_provider_retries_then_failure() -> None:
    calls = 0

    def fail(_symbol: str, _start, _end) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise TimeoutError("network timeout")

    provider = YFinanceMarketProvider(
        retries=3,
        retry_delay_seconds=0,
        history_factory=fail,
    )
    with pytest.raises(RuntimeError, match="failed"):
        provider.fetch_history(
            "0700.HK",
            datetime(2026, 1, 1).date(),
            datetime(2026, 1, 6).date(),
        )
    assert calls == 3


def _calendar_history(symbol: str, start, end) -> pd.DataFrame:
    asset = next(item for item in ASSETS if item.provider_symbol == symbol)
    schedule = xc.get_calendar(asset.exchange_calendar).schedule
    sessions = schedule.loc[
        (schedule.index >= pd.Timestamp(start))
        & (schedule.index <= pd.Timestamp(end))
    ].index
    local_midnights = pd.DatetimeIndex(sessions).tz_localize(asset.timezone)
    return pd.DataFrame(
        {
            "Open": [100.0] * len(sessions),
            "High": [105.0] * len(sessions),
            "Low": [98.0] * len(sessions),
            "Close": [104.0] * len(sessions),
            "Adj Close": [103.5] * len(sessions),
            "Volume": [1200] * len(sessions),
        },
        index=local_midnights,
    )


def _market_frame(asset, session_dates: list[date]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [100.0] * len(session_dates),
            "High": [105.0] * len(session_dates),
            "Low": [98.0] * len(session_dates),
            "Close": [104.0] * len(session_dates),
            "Adj Close": [103.5] * len(session_dates),
            "Volume": [1200] * len(session_dates),
        },
        index=pd.DatetimeIndex(session_dates).tz_localize(asset.timezone),
    )


def _seed_market_session(connection, session_date: date) -> None:
    completed_at = datetime(2026, 1, 20, 12, tzinfo=timezone.utc)

    def fetch(symbol, _start, _end):
        asset = next(item for item in ASSETS if item.provider_symbol == symbol)
        return _market_frame(asset, [session_date])

    ingest_market(
        connection,
        lookback_days=0,
        end_date=session_date,
        provider=YFinanceMarketProvider(history_factory=fetch),
        clock=lambda: completed_at,
    )


def _mark_session_unfinished(
    connection,
    ticker: str,
    session_date: date,
    *,
    delta: timedelta = timedelta(minutes=1),
) -> datetime:
    row = connection.execute(
        """
        SELECT session_close_utc FROM market_observations
        WHERE ticker = ? AND session_date = ?
        """,
        (ticker, session_date.isoformat()),
    ).fetchone()
    close = datetime.fromisoformat(row["session_close_utc"])
    retrieved_at = close - delta
    connection.execute(
        """
        UPDATE market_observations SET retrieved_at_utc = ?
        WHERE ticker = ? AND session_date = ?
        """,
        (retrieved_at.isoformat(), ticker, session_date.isoformat()),
    )
    connection.commit()
    return retrieved_at


def test_valid_existing_observation_is_not_fetched_again(tmp_path) -> None:
    connection = initialize_database(tmp_path / "valid-existing.sqlite3")
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    calls: list[str] = []

    def fetch(symbol, _start, _end):
        calls.append(symbol)
        asset = next(item for item in ASSETS if item.provider_symbol == symbol)
        return _market_frame(asset, [session_date])

    try:
        result = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=YFinanceMarketProvider(history_factory=fetch),
            clock=lambda: datetime(2026, 1, 21, tzinfo=timezone.utc),
        )

        assert result.records_inserted == 0
        assert calls == []
    finally:
        connection.close()


def test_valid_existing_observation_is_preserved_by_sql_upsert(tmp_path) -> None:
    connection = initialize_database(tmp_path / "valid-upsert.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    original = connection.execute(
        """
        SELECT open, high, low, close, volume, retrieved_at_utc
        FROM market_observations WHERE ticker = ? AND session_date = ?
        """,
        (asset.ticker, session_date.isoformat()),
    ).fetchone()
    incoming = MarketObservation(
        ticker=asset.ticker,
        exchange=asset.exchange,
        provider_symbol=asset.provider_symbol,
        session_date=session_date,
        session_close_utc=datetime(2026, 1, 12, 8, tzinfo=timezone.utc),
        open=101.0,
        high=110.0,
        low=99.0,
        close=108.0,
        volume=999,
        currency=asset.currency,
        retrieved_at_utc=datetime(2026, 1, 21, 12, tzinfo=timezone.utc),
        provider_payload_hash="f" * 64,
    )

    try:
        updated = IngestionRepository(connection).persist_market_observations(
            [incoming],
            uuid4(),
        )
        after = connection.execute(
            """
            SELECT open, high, low, close, volume, retrieved_at_utc
            FROM market_observations WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, session_date.isoformat()),
        ).fetchone()

        assert updated == 0
        assert tuple(after) == tuple(original)
    finally:
        connection.close()


def test_existing_unfinished_observation_is_detected_as_invalid(tmp_path) -> None:
    connection = initialize_database(tmp_path / "invalid-existing.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    _mark_session_unfinished(connection, asset.ticker, session_date)

    try:
        assert _missing_sessions(
            connection,
            asset,
            session_date,
            session_date,
        ) == [session_date]
    finally:
        connection.close()


def test_invalid_observation_is_recovered_by_completed_provider_bar(tmp_path) -> None:
    connection = initialize_database(tmp_path / "recovered-existing.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    _mark_session_unfinished(
        connection,
        asset.ticker,
        session_date,
        delta=timedelta(microseconds=1),
    )
    calls: list[str] = []
    completed_at = datetime(2026, 1, 21, 12, tzinfo=timezone.utc)

    def fetch(symbol, _start, _end):
        calls.append(symbol)
        return _market_frame(asset, [session_date])

    try:
        result = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=YFinanceMarketProvider(history_factory=fetch),
            clock=lambda: completed_at,
        )
        row = connection.execute(
            """
            SELECT session_close_utc, retrieved_at_utc FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, session_date.isoformat()),
        ).fetchone()

        assert result.records_inserted == 1
        assert calls == [asset.provider_symbol]
        assert datetime.fromisoformat(row["session_close_utc"]) <= datetime.fromisoformat(
            row["retrieved_at_utc"]
        )
        assert datetime.fromisoformat(row["retrieved_at_utc"]) == completed_at
    finally:
        connection.close()


def test_malformed_legacy_timestamp_is_replaced(tmp_path) -> None:
    connection = initialize_database(tmp_path / "malformed-legacy.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    connection.execute(
        """
        UPDATE market_observations SET retrieved_at_utc = ?
        WHERE ticker = ? AND session_date = ?
        """,
        ("not-a-timestamp", asset.ticker, session_date.isoformat()),
    )
    connection.commit()
    completed_at = datetime(2026, 1, 21, 12, tzinfo=timezone.utc)

    def fetch(_symbol, _start, _end):
        return _market_frame(asset, [session_date])

    try:
        result = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=YFinanceMarketProvider(history_factory=fetch),
            clock=lambda: completed_at,
        )
        row = connection.execute(
            """
            SELECT session_close_utc, retrieved_at_utc FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, session_date.isoformat()),
        ).fetchone()

        assert result.records_inserted == 1
        assert row["session_close_utc"] == "2026-01-12T08:00:00.000000+00:00"
        assert row["retrieved_at_utc"] == "2026-01-21T12:00:00.000000+00:00"
    finally:
        connection.close()


def test_valid_noncanonical_legacy_timestamps_are_not_overwritten(tmp_path) -> None:
    connection = initialize_database(tmp_path / "noncanonical-legacy.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    legacy_close = "2026-01-12T16:00:00+08:00"
    legacy_retrieval = "2026-01-12T17:00:00+08:00"
    connection.execute(
        """
        UPDATE market_observations
        SET session_close_utc = ?, retrieved_at_utc = ?
        WHERE ticker = ? AND session_date = ?
        """,
        (legacy_close, legacy_retrieval, asset.ticker, session_date.isoformat()),
    )
    connection.commit()
    calls: list[str] = []

    def fetch(symbol, _start, _end):
        calls.append(symbol)
        return _market_frame(asset, [session_date])

    try:
        result = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=YFinanceMarketProvider(history_factory=fetch),
            clock=lambda: datetime(2026, 1, 21, 12, tzinfo=timezone.utc),
        )
        row = connection.execute(
            """
            SELECT session_close_utc, retrieved_at_utc FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, session_date.isoformat()),
        ).fetchone()

        assert result.records_inserted == 0
        assert calls == []
        assert row["session_close_utc"] == legacy_close
        assert row["retrieved_at_utc"] == legacy_retrieval
    finally:
        connection.close()


def test_unfinished_provider_bar_does_not_recover_existing_observation(tmp_path) -> None:
    connection = initialize_database(tmp_path / "still-unfinished.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    original_retrieved_at = _mark_session_unfinished(
        connection,
        asset.ticker,
        session_date,
    )
    calls: list[str] = []
    before_close = original_retrieved_at + timedelta(seconds=30)

    def fetch(symbol, _start, _end):
        calls.append(symbol)
        return _market_frame(asset, [session_date])

    try:
        result = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=YFinanceMarketProvider(history_factory=fetch),
            clock=lambda: before_close,
        )
        row = connection.execute(
            """
            SELECT session_close_utc, retrieved_at_utc FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, session_date.isoformat()),
        ).fetchone()

        assert result.records_collected == 0
        assert result.records_inserted == 0
        assert calls == [asset.provider_symbol]
        assert datetime.fromisoformat(row["retrieved_at_utc"]) == original_retrieved_at
        assert _missing_sessions(
            connection,
            asset,
            session_date,
            session_date,
        ) == [session_date]
    finally:
        connection.close()


def test_recovered_observation_remains_idempotent_on_repeat(tmp_path) -> None:
    connection = initialize_database(tmp_path / "recovered-idempotent.sqlite3")
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    _mark_session_unfinished(connection, asset.ticker, session_date)
    calls: list[str] = []
    completed_at = datetime(2026, 1, 21, 12, tzinfo=timezone.utc)

    def fetch(symbol, _start, _end):
        calls.append(symbol)
        return _market_frame(asset, [session_date])

    provider = YFinanceMarketProvider(history_factory=fetch)
    try:
        recovered = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=provider,
            clock=lambda: completed_at,
        )
        calls.clear()

        repeated = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=provider,
            clock=lambda: completed_at,
        )

        assert recovered.records_inserted == 1
        assert repeated.records_inserted == 0
        assert calls == []
        assert connection.execute(
            """
            SELECT COUNT(*) FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, session_date.isoformat()),
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_no_missing_session_uses_injected_clock_for_completion_timestamp(tmp_path) -> None:
    connection = initialize_database(tmp_path / "injected-clock.sqlite3")
    session_date = date(2026, 1, 12)
    _seed_market_session(connection, session_date)
    fixed_time = datetime(
        2026,
        1,
        13,
        0,
        30,
        tzinfo=timezone(timedelta(hours=8)),
    )

    def unexpected_fetch(_symbol, _start, _end):
        pytest.fail("Provider must not be called when all observations are valid")

    try:
        result = ingest_market(
            connection,
            lookback_days=0,
            end_date=session_date,
            provider=YFinanceMarketProvider(history_factory=unexpected_fetch),
            clock=lambda: fixed_time,
        )
        expected_utc = fixed_time.astimezone(timezone.utc).isoformat()
        runs = connection.execute(
            """
            SELECT started_at_utc, completed_at_utc FROM source_runs
            ORDER BY rowid DESC LIMIT ?
            """,
            (len(ASSETS),),
        ).fetchall()

        assert result.records_inserted == 0
        assert len(runs) == len(ASSETS)
        assert all(row["started_at_utc"] == expected_utc for row in runs)
        assert all(row["completed_at_utc"] == expected_utc for row in runs)
    finally:
        connection.close()


def test_market_frame_excludes_sessions_before_requested_start() -> None:
    asset = ASSETS[0]
    frame = _market_frame(asset, [date(2026, 1, 2), date(2026, 1, 5)])

    observations = normalize_market_frame(
        asset,
        frame,
        datetime(2026, 1, 6, tzinfo=timezone.utc),
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 5),
    )

    assert [item.session_date for item in observations] == [date(2026, 1, 5)]


def test_market_frame_excludes_sessions_after_requested_end() -> None:
    asset = ASSETS[0]
    frame = _market_frame(asset, [date(2026, 1, 5), date(2026, 1, 6)])

    observations = normalize_market_frame(
        asset,
        frame,
        datetime(2026, 1, 7, tzinfo=timezone.utc),
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 5),
    )

    assert [item.session_date for item in observations] == [date(2026, 1, 5)]


def test_market_frame_excludes_unfinished_session() -> None:
    asset = ASSETS[0]
    frame = _market_frame(asset, [date(2026, 1, 5)])

    observations = normalize_market_frame(
        asset,
        frame,
        datetime(2026, 1, 5, 7, 59, tzinfo=timezone.utc),
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 5),
    )

    assert observations == []


def test_retrieval_one_microsecond_before_official_close_is_invalid() -> None:
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)

    observations = normalize_market_frame(
        asset,
        _market_frame(asset, [session_date]),
        datetime(2026, 1, 12, 7, 59, 59, 999999, tzinfo=timezone.utc),
        start_date=session_date,
        end_date=session_date,
    )

    assert observations == []


def test_retrieval_exactly_at_official_close_is_valid() -> None:
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)

    observations = normalize_market_frame(
        asset,
        _market_frame(asset, [session_date]),
        datetime(2026, 1, 12, 8, tzinfo=timezone.utc),
        start_date=session_date,
        end_date=session_date,
    )

    assert len(observations) == 1


def test_retrieval_one_microsecond_after_official_close_is_valid() -> None:
    asset = ASSETS[0]
    session_date = date(2026, 1, 12)

    observations = normalize_market_frame(
        asset,
        _market_frame(asset, [session_date]),
        datetime(2026, 1, 12, 8, 0, 0, 1, tzinfo=timezone.utc),
        start_date=session_date,
        end_date=session_date,
    )

    assert len(observations) == 1


def test_market_frame_accepts_session_after_official_close() -> None:
    asset = ASSETS[0]
    frame = _market_frame(asset, [date(2026, 1, 5)])

    observations = normalize_market_frame(
        asset,
        frame,
        datetime(2026, 1, 5, 8, 1, tzinfo=timezone.utc),
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 5),
    )

    assert len(observations) == 1
    assert observations[0].session_close_utc == datetime(
        2026, 1, 5, 8, 0, tzinfo=timezone.utc
    )


def test_market_frame_excludes_non_trading_day() -> None:
    asset = ASSETS[0]
    frame = _market_frame(asset, [date(2026, 1, 4)])

    observations = normalize_market_frame(
        asset,
        frame,
        datetime(2026, 1, 5, 8, 1, tzinfo=timezone.utc),
        start_date=date(2026, 1, 4),
        end_date=date(2026, 1, 4),
    )

    assert observations == []


def test_exchange_calendars_use_exchange_specific_close_times() -> None:
    hong_kong = next(asset for asset in ASSETS if asset.exchange_calendar == "XHKG")
    south_korea = next(asset for asset in ASSETS if asset.exchange_calendar == "XKRX")
    session_date = date(2026, 1, 2)
    retrieved_at = datetime(2026, 1, 2, 7, 0, tzinfo=timezone.utc)

    hk_observations = normalize_market_frame(
        hong_kong,
        _market_frame(hong_kong, [session_date]),
        retrieved_at,
        start_date=session_date,
        end_date=session_date,
    )
    kr_observations = normalize_market_frame(
        south_korea,
        _market_frame(south_korea, [session_date]),
        retrieved_at,
        start_date=session_date,
        end_date=session_date,
    )

    assert hk_observations == []
    assert len(kr_observations) == 1
    assert kr_observations[0].session_close_utc == datetime(
        2026, 1, 2, 6, 30, tzinfo=timezone.utc
    )


def test_expanded_lookback_backfills_older_missing_sessions(tmp_path) -> None:
    connection = initialize_database(tmp_path / "expanded-lookback.sqlite3")
    calls: list[tuple[str, object, object]] = []

    def fetch(symbol, start, end):
        calls.append((symbol, start, end))
        return _calendar_history(symbol, start, end)

    provider = YFinanceMarketProvider(history_factory=fetch)
    try:
        initial = ingest_market(
            connection,
            lookback_days=3,
            end_date=date(2026, 1, 16),
            provider=provider,
        )
        assert initial.records_inserted > 0
        original_count = connection.execute(
            "SELECT COUNT(*) FROM market_observations"
        ).fetchone()[0]

        calls.clear()
        expanded = ingest_market(
            connection,
            lookback_days=10,
            end_date=date(2026, 1, 16),
            provider=provider,
        )
        expanded_count = connection.execute(
            "SELECT COUNT(*) FROM market_observations"
        ).fetchone()[0]

        assert expanded.records_inserted > 0
        assert expanded_count > original_count
        assert min(
            date.fromisoformat(row["session_date"])
            for row in connection.execute(
                "SELECT session_date FROM market_observations"
            )
        ) == date(2026, 1, 6)
        assert calls
        assert all(start == date(2026, 1, 6) for _, start, _ in calls)
    finally:
        connection.close()


def test_ingestion_recovers_missing_middle_session(tmp_path) -> None:
    connection = initialize_database(tmp_path / "middle-gap.sqlite3")
    end_date = date(2026, 1, 20)
    now = datetime(2026, 1, 21, 12, tzinfo=timezone.utc)
    calls: list[tuple[str, date, date]] = []

    def fetch(symbol, start, end):
        calls.append((symbol, start, end))
        return _calendar_history(symbol, start, end)

    provider = YFinanceMarketProvider(history_factory=fetch)
    asset = ASSETS[0]
    try:
        initial = ingest_market(
            connection,
            lookback_days=20,
            end_date=end_date,
            provider=provider,
            clock=lambda: now,
        )
        assert initial.records_inserted > 0

        sessions = [
            date.fromisoformat(row["session_date"])
            for row in connection.execute(
                """
                SELECT session_date FROM market_observations
                WHERE ticker = ? ORDER BY session_date
                """,
                (asset.ticker,),
            )
        ]
        missing_date = sessions[len(sessions) // 2]
        connection.execute(
            """
            DELETE FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, missing_date.isoformat()),
        )
        connection.commit()
        calls.clear()

        recovered = ingest_market(
            connection,
            lookback_days=20,
            end_date=end_date,
            provider=provider,
            clock=lambda: now,
        )

        assert recovered.records_inserted == 1
        assert calls == [(asset.provider_symbol, missing_date, end_date)]
        assert connection.execute(
            """
            SELECT COUNT(*) FROM market_observations
            WHERE ticker = ? AND session_date = ?
            """,
            (asset.ticker, missing_date.isoformat()),
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_repeated_market_window_ingestion_is_idempotent(tmp_path) -> None:
    connection = initialize_database(tmp_path / "idempotent-window.sqlite3")
    end_date = date(2026, 1, 20)
    now = datetime(2026, 1, 21, 12, tzinfo=timezone.utc)
    calls: list[str] = []

    def fetch(symbol, start, end):
        calls.append(symbol)
        return _calendar_history(symbol, start, end)

    provider = YFinanceMarketProvider(history_factory=fetch)
    try:
        first = ingest_market(
            connection,
            lookback_days=20,
            end_date=end_date,
            provider=provider,
            clock=lambda: now,
        )
        first_count = connection.execute(
            "SELECT COUNT(*) FROM market_observations"
        ).fetchone()[0]
        calls.clear()

        second = ingest_market(
            connection,
            lookback_days=20,
            end_date=end_date,
            provider=provider,
            clock=lambda: now,
        )
        second_count = connection.execute(
            "SELECT COUNT(*) FROM market_observations"
        ).fetchone()[0]

        assert first.records_inserted == first_count > 0
        assert second.records_inserted == 0
        assert second_count == first_count
        assert calls == []
    finally:
        connection.close()


def test_incremental_ingestion_starts_at_next_missing_exchange_session(tmp_path) -> None:
    connection = initialize_database(tmp_path / "incremental.sqlite3")
    calls: list[tuple[str, object, object]] = []

    def fetch(symbol, start, end):
        calls.append((symbol, start, end))
        return _calendar_history(symbol, start, end)

    provider = YFinanceMarketProvider(history_factory=fetch)
    try:
        ingest_market(
            connection,
            lookback_days=3,
            end_date=date(2026, 1, 16),
            provider=provider,
        )
        calls.clear()
        result = ingest_market(
            connection,
            lookback_days=3,
            end_date=date(2026, 1, 20),
            provider=provider,
        )
        assert result.records_inserted > 0
        assert calls
        assert all(start == date(2026, 1, 19) for _, start, _ in calls)
    finally:
        connection.close()


def test_market_retrieval_timestamp_is_after_provider_response(tmp_path) -> None:
    connection = initialize_database(tmp_path / "retrieval-time.sqlite3")
    response_returned_at: dict[str, datetime] = {}

    def fetch(symbol, start, end):
        frame = _calendar_history(symbol, start, end)
        response_returned_at[symbol] = datetime.now(timezone.utc)
        return frame

    try:
        ingest_market(
            connection,
            lookback_days=3,
            end_date=date(2026, 1, 16),
            provider=YFinanceMarketProvider(history_factory=fetch),
        )
        rows = connection.execute(
            "SELECT ticker, retrieved_at_utc FROM market_observations"
        ).fetchall()
        assert rows
        assert all(
            datetime.fromisoformat(row["retrieved_at_utc"])
            >= response_returned_at[row["ticker"]]
            for row in rows
        )
    finally:
        connection.close()


@pytest.mark.parametrize(
    "invalid_incoming_close",
    [
        "not-a-timestamp",
        "2026-01-12T08:00:00",
    ],
)
def test_invalid_incoming_close_does_not_request_replacement(
    invalid_incoming_close: str,
) -> None:
    result = _market_observation_needs_replacement(
        "2026-01-12T08:00:00.000000+00:00",
        "2026-01-12T09:00:00.000000+00:00",
        invalid_incoming_close,
    )
    assert result == 0


@pytest.mark.parametrize(
    ("stored_close", "stored_retrieved_at"),
    [
        ("not-a-timestamp", "2026-01-12T09:00:00+00:00"),
        (
            "2026-01-12T08:00:00+00:00",
            "not-a-timestamp",
        ),
        (
            "2026-01-12T08:00:00",
            "2026-01-12T09:00:00+00:00",
        ),
        (
            "2026-01-12T08:00:00+00:00",
            "2026-01-12T09:00:00",
        ),
    ],
)
def test_invalid_stored_timestamps_request_replacement(
    stored_close: str,
    stored_retrieved_at: str,
) -> None:
    result = _market_observation_needs_replacement(
        stored_close,
        stored_retrieved_at,
        "2026-01-12T08:00:00.000000+00:00",
    )
    assert result == 1


def test_replacement_udf_preserves_microsecond_precision() -> None:
    official_close = "2026-01-12T08:00:00.000000+00:00"

    assert _market_observation_needs_replacement(
        official_close,
        "2026-01-12T07:59:59.999999+00:00",
        official_close,
    ) == 1

    assert _market_observation_needs_replacement(
        official_close,
        "2026-01-12T08:00:00.000000+00:00",
        official_close,
    ) == 0
