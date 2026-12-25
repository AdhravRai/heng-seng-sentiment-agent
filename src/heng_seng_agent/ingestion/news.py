from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import requests
from exa_py import Exa
from exa_py.api import ExaJSONEncoder

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.domain.models import Asset, NewsArticle, RawPayload, SourceRun, SourceStatus
from heng_seng_agent.domain.url_utils import canonicalize_url
from heng_seng_agent.ingestion.repository import IngestionRepository


class _TimedExa(Exa):
    def __init__(self, api_key: str, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(api_key=api_key)

    def request(
        self,
        endpoint: str,
        data: dict[str, Any] | str | None = None,
        method: str = "POST",
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        request_headers = {**self.headers, **(headers or {})}
        body = (
            data
            if isinstance(data, str) or data is None
            else json.dumps(data, cls=ExaJSONEncoder)
        )
        response = requests.request(
            method,
            f"{self.base_url}{endpoint}",
            headers=request_headers,
            params=params,
            data=body,
            timeout=self.timeout_seconds,
        )
        if response.status_code >= 400:
            raise ValueError(
                f"Request failed with status code {response.status_code}: {response.text}"
            )
        return response.json()


def _is_retryable_exa_error(error: Exception) -> bool:
    if isinstance(
        error,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return True
    match = re.search(r"status code\s*:?\s*(\d{3})", str(error), flags=re.IGNORECASE)
    if match is None:
        return False
    status_code = int(match.group(1))
    return status_code == 429 or 500 <= status_code <= 599


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _to_jsonable(value.model_dump(mode="json"))
    if hasattr(value, "results"):
        result = {"results": _to_jsonable(value.results)}
        for name in ("autoprompt_string", "resolved_search_type", "auto_date"):
            field_value = getattr(value, name, None)
            if field_value is not None:
                result[name] = _to_jsonable(field_value)
        return result
    if hasattr(value, "__dict__"):
        return {
            key: _to_jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


def parse_exa_datetime(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Invalid Exa news timestamp")
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Exa news timestamp must include timezone information")
    return parsed.astimezone(timezone.utc)


def _value(item: object, name: str, default: object = None) -> object:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


class ExaNewsProvider:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        retries: int = 3,
        retry_delay_seconds: float = 1.0,
        timeout_seconds: float = 20.0,
        search_factory: Callable[[str, str, dict[str, object]], object] | None = None,
    ) -> None:
        if retries < 1:
            raise ValueError("retries must be at least 1")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must not be negative")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.api_key = api_key
        self.retries = retries
        self.retry_delay_seconds = retry_delay_seconds
        self.timeout_seconds = timeout_seconds
        self.search_factory = search_factory

    def search(
        self,
        asset: Asset,
        start_date: date,
        end_date: date,
        num_results: int = 10,
    ) -> object:
        if not self.api_key and self.search_factory is None:
            raise RuntimeError("EXA_API_KEY is not configured")

        query = (
            f"{asset.name} {asset.ticker} {asset.provider_symbol} "
            "financial news earnings stock market"
        )
        parameters = {
            "type": "auto",
            "category": "news",
            "num_results": num_results,
            "start_published_date": f"{start_date.isoformat()}T00:00:00.000Z",
            "end_published_date": f"{end_date.isoformat()}T23:59:59.999Z",
            "text": True,
            "summary": True,
            "highlights": True,
        }
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                if self.search_factory is not None:
                    return self.search_factory(query, asset.ticker, parameters)

                client = _TimedExa(self.api_key, self.timeout_seconds)
                return client.search_and_contents(query, **parameters)
            except Exception as exc:
                last_error = exc
                if not _is_retryable_exa_error(exc) or attempt + 1 >= self.retries:
                    raise RuntimeError(f"Exa search failed for {asset.ticker}: {exc}") from exc
                time.sleep(self.retry_delay_seconds * (2**attempt))
        raise RuntimeError(f"Exa search failed for {asset.ticker}: {last_error}") from last_error


def normalize_news_results(
    asset: Asset,
    response: object,
    retrieved_at: datetime,
) -> list[NewsArticle]:
    results = _value(response, "results", [])
    if results is None:
        results = []
    articles: list[NewsArticle] = []
    seen_urls: set[str] = set()
    for item in results:
        original_url = _value(item, "url")
        if not isinstance(original_url, str):
            continue
        try:
            canonical_url = canonicalize_url(original_url)
        except ValueError:
            continue
        if canonical_url in seen_urls:
            continue

        headline = _value(item, "title")
        if not isinstance(headline, str) or not headline.strip():
            continue
        timestamp = _value(
            item,
            "published_date",
            _value(item, "publishedDate", _value(item, "datePublished")),
        )
        try:
            published_at = parse_exa_datetime(timestamp)
        except ValueError:
            continue

        text = _value(item, "text")
        summary = _value(item, "summary")
        highlights = _value(item, "highlights")
        if not isinstance(text, str) or not text.strip():
            text = None
        if not isinstance(summary, str) or not summary.strip():
            if isinstance(highlights, list):
                summary = "\n".join(str(value) for value in highlights if str(value).strip()) or None
            else:
                summary = None

        score = _value(item, "score", 0.0)
        try:
            relevance_score = max(0.0, min(1.0, float(score)))
        except (TypeError, ValueError):
            relevance_score = 0.0
        source = urlsplit(canonical_url).hostname or "exa"

        payload = json.dumps({
            "url": canonical_url,
            "title": headline.strip(),
            "published": published_at.isoformat(),
            "score": relevance_score,
        }, sort_keys=True)
        article_id = hashlib.sha256(payload.encode()).hexdigest()
        articles.append(NewsArticle(
            article_id=article_id,
            ticker=asset.ticker,
            headline=headline.strip(),
            published_at_utc=published_at,
            collected_at_utc=retrieved_at,
            source=source.strip()[:300],
            original_url=original_url,
            canonical_url=canonical_url,
            article_text=text,
            summary=summary,
            relevance_score=relevance_score,
            provider_payload_hash=hashlib.sha256(
                json.dumps(
                    {"ticker": asset.ticker, "result": _to_jsonable(item)},
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode()
            ).hexdigest(),
        ))
        seen_urls.add(canonical_url)
    return articles


def ingest_news(
    connection: sqlite3.Connection,
    *,
    lookback_days: int = 30,
    end_date: date | None = None,
    provider: ExaNewsProvider | None = None,
    api_key: str | None = None,
) -> dict[str, object]:
    if provider is None:
        provider = ExaNewsProvider(api_key=api_key)
    if not provider.api_key and provider.search_factory is None:
        retrieved_at = datetime.now(timezone.utc)
        run = SourceRun(
            source="exa",
            ticker=None,
            status=SourceStatus.NOT_CONFIGURED,
            started_at_utc=retrieved_at,
            completed_at_utc=retrieved_at,
            error_message="EXA_API_KEY is not configured",
        )
        IngestionRepository(connection).start_run(run)
        connection.commit()
        return {
            "status": SourceStatus.NOT_CONFIGURED.value,
            "assets_attempted": len(ASSETS),
            "assets_succeeded": 0,
            "assets_failed": 0,
            "records_collected": 0,
            "records_inserted": 0,
            "errors": ("EXA_API_KEY is not configured",),
        }

    repository = IngestionRepository(connection)
    end = end_date or datetime.now(timezone.utc).date()
    start = end - timedelta(days=lookback_days)
    retrieved_at = datetime.now(timezone.utc)
    successes = 0
    failures: list[str] = []
    collected = 0
    inserted = 0

    try:
        connection.execute("BEGIN")
        for asset in ASSETS:
            started_at = datetime.now(timezone.utc)
            run = SourceRun(
                source="exa",
                ticker=asset.ticker,
                status=SourceStatus.AVAILABLE,
                started_at_utc=started_at,
            )
            try:
                response = provider.search(asset, start, end)
                retrieved_at = datetime.now(timezone.utc)
                articles = normalize_news_results(asset, response, retrieved_at)
                collected += len(articles)

                provider_payload = {
                    "ticker": asset.ticker,
                    "provider_symbol": asset.provider_symbol,
                    "response": _to_jsonable(response),
                }
                payload_hash = hashlib.sha256(
                    json.dumps(
                        provider_payload,
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest()
                repository.record_raw_payload(RawPayload(
                    source="exa",
                    payload_hash=payload_hash,
                    payload=provider_payload,
                    collected_at_utc=retrieved_at,
                ))
                inserted += repository.persist_news_articles(articles)
                successes += 1
                run.status = SourceStatus.AVAILABLE
                run.completed_at_utc = datetime.now(timezone.utc)
                run.records_collected = len(articles)
                repository.start_run(run)
            except Exception as exc:
                run.status = SourceStatus.ERROR
                run.completed_at_utc = datetime.now(timezone.utc)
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
    return {
        "status": status.value,
        "assets_attempted": len(ASSETS),
        "assets_succeeded": successes,
        "assets_failed": len(failures),
        "records_collected": collected,
        "records_inserted": inserted,
        "errors": tuple(failures),
    }
