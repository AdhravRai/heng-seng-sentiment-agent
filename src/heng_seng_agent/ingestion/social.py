from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from uuid import UUID

from pydantic import ValidationError

from heng_seng_agent.domain.models import (
    Asset,
    RawPayload,
    SocialPost,
    SourceRun,
    SourceStatus,
)
from heng_seng_agent.ingestion.apify import (
    ActorRunner,
    ApifyRESTClient,
)
from heng_seng_agent.ingestion.repository import IngestionRepository
from heng_seng_agent.ingestion.social_normalizers import (
    actor_input_error,
    matching_assets,
    normalize_item,
    payload_hash,
    source_jobs,
)


@dataclass(frozen=True)
class SocialIngestionResult:
    status: SourceStatus
    sources_attempted: int
    sources_succeeded: int
    sources_failed: int
    records_collected: int
    records_inserted: int
    errors: tuple[str, ...]


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Social ingestion clock must return a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _store_run(
    connection: sqlite3.Connection,
    run_id: UUID,
    status: SourceStatus,
    completed_at: datetime,
    records_collected: int,
    error: str | None,
    provider_run_id: str | None,
) -> None:
    connection.execute(
        """
        UPDATE source_runs
        SET status = ?, completed_at_utc = ?, records_collected = ?,
            error_message = ?, provider_run_id = ?
        WHERE run_id = ?
        """,
        (
            status.value,
            completed_at.isoformat(),
            records_collected,
            error,
            provider_run_id,
            str(run_id),
        ),
    )


def _record_run_start(
    connection: sqlite3.Connection,
    source: str,
    clock: Callable[[], datetime],
) -> SourceRun:
    run = SourceRun(
        source=source,
        status=SourceStatus.RUNNING,
        started_at_utc=_utc(clock()),
    )
    IngestionRepository(connection).start_run(run)
    connection.commit()
    return run


def _record_run_end(
    connection: sqlite3.Connection,
    run: SourceRun,
    status: SourceStatus,
    error: str,
    clock: Callable[[], datetime],
) -> None:
    with connection:
        _store_run(
            connection,
            run.run_id,
            status,
            _utc(clock()),
            0,
            error,
            None,
        )


def ingest_social(
    connection: sqlite3.Connection,
    *,
    apify_token: str | None,
    lookback_days: int = 10,
    max_results_per_query: int = 10,
    max_total_charge_usd: float = 1.0,
    allow_paid_runs: bool = False,
    runner: ActorRunner | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> SocialIngestionResult:
    if lookback_days < 1:
        raise ValueError("lookback_days must be at least 1")
    if not 10 <= max_results_per_query <= 3000:
        raise ValueError("max_results_per_query must be between 10 and 3000")
    if not math.isfinite(max_total_charge_usd) or max_total_charge_usd <= 0:
        raise ValueError("max_total_charge_usd must be greater than zero")

    ingestion_started = _utc(clock())
    cutoff = ingestion_started - timedelta(days=lookback_days)
    jobs = source_jobs(lookback_days, max_results_per_query, cutoff)
    if runner is None and apify_token:
        runner = ApifyRESTClient(apify_token)

    succeeded = partial = failed = collected = inserted = 0
    errors: list[str] = []
    for job in jobs:
        source_name = f"apify:{job.source}"
        if not apify_token:
            message = "APIFY_API_TOKEN is not configured"
            run = _record_run_start(connection, source_name, clock)
            _record_run_end(
                connection, run, SourceStatus.NOT_CONFIGURED, message, clock
            )
            failed += 1
            errors.append(f"{job.source}: {message}")
            continue
        if not allow_paid_runs:
            message = "paid Apify runs require --allow-paid-runs"
            run = _record_run_start(connection, source_name, clock)
            _record_run_end(connection, run, SourceStatus.DISABLED, message, clock)
            failed += 1
            errors.append(f"{job.source}: {message}")
            continue
        if runner is None:
            raise RuntimeError("Apify actor runner was not initialized")

        run = _record_run_start(connection, source_name, clock)
        repository = IngestionRepository(connection)
        provider_run_id: str | None = None
        try:
            response = runner.run(
                job.actor_id,
                job.run_input,
                max_total_charge_usd / len(jobs),
            )
            provider_run_id = response.run_id
            retrieved_at = _utc(clock())
            posts: dict[str, SocialPost] = {}
            raw_payloads: dict[str, RawPayload] = {}
            source_errors: list[str] = []

            for index, item in enumerate(response.items):
                assets = matching_assets(job.source, item, job.assets)
                associations: tuple[Asset | None, ...] = (
                    assets if assets else (None,)
                )
                for asset in associations:
                    ticker = asset.ticker if asset else None
                    raw = RawPayload(
                        source=source_name,
                        payload_hash=payload_hash(
                            job.source,
                            ticker,
                            {
                                "provider_run_id": response.run_id,
                                "response": item,
                            },
                        ),
                        payload={
                            "associated_ticker": ticker,
                            "provider_run_id": provider_run_id,
                            "response": item,
                        },
                        collected_at_utc=retrieved_at,
                    )
                    raw_payloads[raw.payload_hash] = raw

                notice_error = actor_input_error(job.source, item)
                if notice_error:
                    source_errors.append(notice_error)
                    continue
                for asset in assets:
                    try:
                        post = normalize_item(
                            job.source,
                            item,
                            asset,
                            retrieved_at,
                            cutoff,
                            provider_run_id,
                        )
                    except (ValidationError, TypeError, ValueError) as exc:
                        source_errors.append(
                            f"dataset item {index} for {asset.ticker}: {exc}"
                        )
                        continue
                    if post is not None:
                        posts[post.post_id] = post

            run_status = (
                SourceStatus.PARTIAL if source_errors else SourceStatus.AVAILABLE
            )
            with connection:
                inserted += repository.persist_social_posts(posts.values())
                for raw in raw_payloads.values():
                    repository.record_raw_payload(raw)
                _store_run(
                    connection,
                    run.run_id,
                    run_status,
                    _utc(clock()),
                    len(posts),
                    "; ".join(source_errors)[:2000] or None,
                    provider_run_id,
                )
            collected += len(posts)
            if source_errors:
                partial += 1
                failed += 1
                errors.extend(f"{job.source}: {error}" for error in source_errors)
            else:
                succeeded += 1
        except Exception as exc:
            _record_run_end(
                connection,
                run,
                SourceStatus.ERROR,
                str(exc)[:2000],
                clock,
            )
            failed += 1
            errors.append(f"{job.source}: {exc}")

    if succeeded == len(jobs):
        status = SourceStatus.AVAILABLE
    elif succeeded or partial:
        status = SourceStatus.PARTIAL
    elif all("not configured" in error for error in errors):
        status = SourceStatus.NOT_CONFIGURED
    elif all("require --allow-paid-runs" in error for error in errors):
        status = SourceStatus.DISABLED
    else:
        status = SourceStatus.ERROR
    return SocialIngestionResult(
        status=status,
        sources_attempted=len(jobs),
        sources_succeeded=succeeded,
        sources_failed=failed,
        records_collected=collected,
        records_inserted=inserted,
        errors=tuple(errors),
    )
