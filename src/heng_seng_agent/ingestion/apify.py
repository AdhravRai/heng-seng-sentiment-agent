from __future__ import annotations

import time
from typing import Any, Callable, Protocol
from urllib.parse import quote

import requests
from pydantic import BaseModel


LIHKG_ACTOR = "claude_code_reviewer/lihkg-scraper-en"
NAVER_ACTOR = "hgservices/naver-stock-discussion-scraper"
TELEGRAM_ACTOR = "lofomachines/telegram-keyword-search-scraper"
APIFY_API_BASE = "https://api.apify.com/v2"
MAX_ACTOR_RUNTIME_SECONDS = 240
DATASET_PAGE_SIZE = 1000


class ActorRunData(BaseModel):
    id: str
    status: str
    defaultDatasetId: str


class ActorRunResponse(BaseModel):
    data: ActorRunData


class ActorDatasetResult(BaseModel):
    run_id: str
    items: list[dict[str, Any]]


class ActorRunner(Protocol):
    def run(
        self,
        actor_id: str,
        run_input: dict[str, object],
        max_total_charge_usd: float,
    ) -> ActorDatasetResult: ...


class ApifyRESTClient:
    """Small REST adapter for actor runs and paginated datasets."""

    def __init__(
        self,
        token: str,
        *,
        session: requests.Session | None = None,
        timeout: tuple[float, float] = (10.0, 70.0),
        max_attempts: int = 3,
        retry_delay: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not token.strip():
            raise ValueError("Apify token must not be blank")
        self.token = token
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.sleep = sleep
        self.monotonic = monotonic

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, object] | None = None,
        json_body: dict[str, object] | None = None,
    ) -> requests.Response:
        is_read = method.upper() == "GET"
        for attempt in range(self.max_attempts):
            try:
                response = self.session.request(
                    method,
                    url,
                    headers={"Authorization": f"Bearer {self.token}"},
                    params=params,
                    json=json_body,
                    timeout=self.timeout,
                )
            except requests.RequestException:
                if not is_read or attempt + 1 >= self.max_attempts:
                    raise
                self.sleep(self.retry_delay * (2**attempt))
                continue

            retryable = response.status_code == 429 or (
                is_read and 500 <= response.status_code <= 599
            )
            if retryable and attempt + 1 < self.max_attempts:
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = min(float(retry_after), 30.0) if retry_after else (
                        self.retry_delay * (2**attempt)
                    )
                except ValueError:
                    delay = self.retry_delay * (2**attempt)
                self.sleep(max(delay, 0.0))
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("Apify request exhausted its retry attempts")

    def run(
        self,
        actor_id: str,
        run_input: dict[str, object],
        max_total_charge_usd: float,
    ) -> ActorDatasetResult:
        encoded_actor = quote(actor_id.replace("/", "~"), safe="~")
        run_response = self._request(
            "POST",
            f"{APIFY_API_BASE}/acts/{encoded_actor}/runs",
            params={
                "maxTotalChargeUsd": max_total_charge_usd,
                "timeout": MAX_ACTOR_RUNTIME_SECONDS,
            },
            json_body=run_input,
        )
        run = ActorRunResponse.model_validate(run_response.json()).data
        deadline = self.monotonic() + MAX_ACTOR_RUNTIME_SECONDS + 70

        while run.status not in {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}:
            if self.monotonic() >= deadline:
                raise TimeoutError(f"Apify actor {actor_id} did not finish in time")
            response = self._request(
                "GET",
                f"{APIFY_API_BASE}/actor-runs/{quote(run.id, safe='')}",
                params={"waitForFinish": 60},
            )
            run = ActorRunResponse.model_validate(response.json()).data

        if run.status != "SUCCEEDED":
            raise RuntimeError(
                f"Apify actor {actor_id} finished with status {run.status}"
            )
        items = self._read_dataset(run.defaultDatasetId)
        return ActorDatasetResult(run_id=run.id, items=items)

    def _read_dataset(self, dataset_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        offset = 0
        for _ in range(100):
            response = self._request(
                "GET",
                f"{APIFY_API_BASE}/datasets/{quote(dataset_id, safe='')}/items",
                params={
                    "format": "json",
                    "offset": offset,
                    "limit": DATASET_PAGE_SIZE,
                },
            )
            page = response.json()
            if not isinstance(page, list) or any(
                not isinstance(item, dict) for item in page
            ):
                raise ValueError("Apify dataset page must be a JSON object array")
            items.extend(page)
            if len(page) < DATASET_PAGE_SIZE:
                return items
            offset += len(page)
        raise RuntimeError("Apify dataset exceeded the 100-page safety limit")
