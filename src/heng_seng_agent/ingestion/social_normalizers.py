from __future__ import annotations
import re
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.domain.models import Asset, SocialPost
from heng_seng_agent.domain.url_utils import canonicalize_url
from heng_seng_agent.ingestion.apify import (
    LIHKG_ACTOR,
    NAVER_ACTOR,
    TELEGRAM_ACTOR,
)


@dataclass(frozen=True)
class SourceJob:
    source: str
    actor_id: str
    assets: tuple[Asset, ...]
    run_input: dict[str, object]


def source_jobs(
    lookback_days: int,
    max_results_per_query: int,
    cutoff: datetime,
) -> tuple[SourceJob, ...]:
    hong_kong = tuple(asset for asset in ASSETS if asset.exchange.value == "HKEX")
    korea = tuple(asset for asset in ASSETS if asset.exchange.value == "KRX")
    hk_keywords = list(dict.fromkeys(
        keyword for asset in hong_kong for keyword in search_keywords(asset)
    ))
    kr_keywords = list(dict.fromkeys(
        keyword for asset in korea for keyword in search_keywords(asset)
    ))
    korean_date = cutoff.astimezone(ZoneInfo("Asia/Seoul")).date().isoformat()
    return (
        SourceJob(
            source="lihkg",
            actor_id=LIHKG_ACTOR,
            assets=hong_kong,
            run_input={
                "mode": "search",
                "keywords": hk_keywords,
                "order": "desc_reply_time",
                "dateFrom": f"{lookback_days}d",
                "maxItems": min(max_results_per_query, 2000),
                "aiLabels": False,
            },
        ),
        SourceJob(
            source="telegram",
            actor_id=TELEGRAM_ACTOR,
            assets=hong_kong,
            run_input={
                "mode": "keyword",
                "keywords": hk_keywords,
                "maxResultsPerKeyword": max_results_per_query,
                "afterDate": cutoff.date().isoformat(),
                "countryCode": "hk",
                "languageCode": "zh",
            },
        ),
        SourceJob(
            source="naver",
            actor_id=NAVER_ACTOR,
            assets=korea,
            run_input={
                "stocks": [asset.discussion_code for asset in korea],
                "dateFrom": korean_date,
                "maxResults": max_results_per_query,
            },
        ),
        SourceJob(
            source="telegram",
            actor_id=TELEGRAM_ACTOR,
            assets=korea,
            run_input={
                "mode": "keyword",
                "keywords": kr_keywords,
                "maxResultsPerKeyword": max_results_per_query,
                "afterDate": cutoff.date().isoformat(),
                "countryCode": "kr",
                "languageCode": "ko",
            },
        ),
    )


def search_keywords(asset: Asset) -> tuple[str, ...]:
    """Build source-native search terms using English and local aliases."""
    aliases = SOCIAL_ASSET_ALIASES.get(asset.ticker, ())

    values = [asset.name, asset.provider_symbol]
    values.extend(aliases)
    values.extend((f"{asset.name} stock", f"{asset.name} shares"))

    values.extend(
        f"{alias} stock"
        for alias in aliases
        if re.fullmatch(r"[A-Za-z0-9 .&'-]+", alias)
    )

    return tuple(dict.fromkeys(
        value.strip()
        for value in values
        if value and value.strip()
    ))





SOCIAL_ASSET_ALIASES: dict[str, tuple[str, ...]] = {
    "0700.HK": ("腾讯", "騰訊", "腾讯控股", "騰訊控股"),
    "9988.HK": ("阿里巴巴", "阿里巴巴集团", "阿里巴巴集團"),
    "0005.HK": ("汇丰", "匯豐", "汇丰控股", "匯豐控股"),
    "3690.HK": ("美团", "美團", "美团点评", "美團點評"),
    "1810.HK": ("小米集团", "小米集團", "小米"),
    "005930.KS": ("삼성전자", "Samsung Electronics"),
    "000660.KS": ("SK하이닉스", "SK hynix"),
    "035420.KS": ("네이버", "NAVER"),
    "035720.KS": ("카카오", "Kakao"),
    "005380.KS": ("현대차", "현대자동차", "Hyundai Motor"),
}



def matching_assets(
    source: str,
    item: dict[str, Any],
    assets: tuple[Asset, ...],
) -> tuple[Asset, ...]:
    if source == "naver":
        stock_code = str(item.get("stockCode") or "").strip()
        return tuple(
            asset for asset in assets
            if asset.discussion_code == stock_code
        )

    text_parts = (
        item.get("title"),
        item.get("text"),
        item.get("content"),
        item.get("own_text"),
    )

    searchable = " ".join(
        value for value in text_parts if isinstance(value, str)
    ).casefold()

    searchable = re.sub(r"<[^>]+>", "", searchable)

    searchable = re.sub(r"https?://\S+", " ", searchable)
    searchable = re.sub(
        r"\[[^\]]*(?:screenshot|image|photo)[^\]]*\]",
        " ",
        searchable,
        flags=re.IGNORECASE,
    )
    searchable = re.sub(
        r"\b[\w.-]+\.(?:jpg|jpeg|png|gif|webp|mp4|mov|pdf)\b",
        " ",
        searchable,
        flags=re.IGNORECASE,
    )

    matches = []

    for asset in assets:
        aliases = (
            asset.name,
            asset.provider_symbol,
            *SOCIAL_ASSET_ALIASES.get(asset.ticker, ()),
        )

        matched = False

        for alias in aliases:
            alias = alias.casefold().strip()
            if not alias:
                continue
            if re.search(r"[가-힣一-龯]", alias):
                if alias in searchable:
                    matched = True
                    break
            elif re.search(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                searchable,
            ):
                matched = True
                break

        if matched:
            matches.append(asset)

    return tuple(matches)



def parse_timestamp(value: object) -> tuple[datetime, str, str]:
    if isinstance(value, datetime):
        original = value.isoformat()
        parsed = value
    elif isinstance(value, str) and value.strip():
        original = value
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
    else:
        raise ValueError("publication timestamp is missing or invalid")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("publication timestamp must include a timezone")
    source_timezone = parsed.tzname() or str(parsed.tzinfo)
    return parsed.astimezone(timezone.utc), original, source_timezone


def count(value: object, field_name: str, *, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative integer") from exc
    if not numeric.is_integer() or numeric < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return int(numeric)


def reactions(value: object) -> dict[str, int] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("reactions must be an object")
    return {
        str(reaction): count(amount, "reaction count")
        for reaction, amount in value.items()
    }


def identity(source: str, item: dict[str, Any], url: str) -> str:
    if source == "naver":
        value = item.get("postId")
    elif source == "lihkg":
        value = item.get("reply_id") or item.get("thread_id")
    else:
        value = f"{item.get('source_id', '')}:{item.get('id', '')}"
    return str(value) if value not in (None, "", ":") else url


def payload_hash(source: str, ticker: str | None, item: dict[str, Any]) -> str:
    serialized = json.dumps(
        {"source": source, "ticker": ticker, "item": item},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def normalize_item(
    source: str,
    item: dict[str, Any],
    asset: Asset,
    collected_at: datetime,
    cutoff: datetime,
    provider_run_id: str,
) -> SocialPost | None:
    time_field = {
        "naver": "writtenAt",
        "lihkg": "created_at",
        "telegram": "date",
    }[source]
    published_at, published_original, source_timezone = parse_timestamp(
        item.get(time_field)
    )
    if published_at < cutoff:
        return None
    if published_at > collected_at:
        raise ValueError("publication timestamp is after retrieval time")

    if source == "naver":
        url_value = item.get("url")
        text_value = item.get("text") or item.get("title")
        title = item.get("title")
        author_name = item.get("author")
        author_identifier = item.get("authorProfileId") or author_name
        likes = count(item.get("likes"), "likes")
        dislikes = count(item.get("dislikes"), "dislikes")
        comments = count(item.get("comments"), "comments")
        reposts = count(item.get("reposts", item.get("repost_count")), "reposts")
        views = count(item.get("views"), "views")
        reaction_counts = None
        source_post_id = item.get("postId")
    elif source == "lihkg":
        url_value = item.get("thread_url")
        text_value = item.get("own_text") or item.get("content") or item.get("title")
        title = item.get("title")
        author_name = item.get("author")
        author_identifier = author_name
        likes = count(item.get("like_count"), "likes")
        dislikes = count(item.get("dislike_count"), "dislikes")
        comments = count(item.get("reply_count"), "comments")
        reposts = count(item.get("reposts", item.get("repost_count")), "reposts")
        views = count(item.get("view_count"), "views")
        reaction_counts = None
        source_post_id = item.get("reply_id") or item.get("thread_id")
    else:
        url_value = item.get("source_url")
        text_value = item.get("text")
        title = None
        author_name = item.get("sender") or item.get("source_name")
        author_identifier = item.get("sender")
        likes = 0
        dislikes = None
        comments = count(item.get("comment_count"), "comments")
        reposts = count(item.get("reposts", item.get("repost_count")), "reposts")
        views = count(item.get("view_count"), "views")
        reaction_counts = reactions(item.get("reactions"))
        source_post_id = f"{item.get('source_id', '')}:{item.get('id', '')}"

    if not isinstance(url_value, str) or not url_value.strip():
        raise ValueError("source URL is missing")
    if not isinstance(text_value, str) or not text_value.strip():
        raise ValueError("post text and title are missing")
    original_url = url_value.strip()
    canonical_url = canonicalize_url(original_url)
    external_id = str(source_post_id or identity(source, item, canonical_url))
    stable_id = hashlib.sha256(
        f"{source}\0{asset.ticker}\0{external_id}".encode("utf-8")
    ).hexdigest()
    follower_count = item.get("follower_count", item.get("followerCount"))
    return SocialPost(
        post_id=stable_id,
        source_post_id=external_id,
        ticker=asset.ticker,
        asset_name=asset.name,
        source=source,
        author_identifier=(
            str(author_identifier) if author_identifier is not None else None
        ),
        author_name=str(author_name) if author_name is not None else None,
        title=str(title) if title is not None else None,
        text=text_value.strip(),
        published_at_utc=published_at,
        published_at_original=published_original,
        source_timezone=source_timezone,
        collected_at_utc=collected_at,
        likes=likes,
        comments=comments,
        reposts=reposts,
        views=views,
        follower_count=(
            count(follower_count, "follower_count")
            if follower_count is not None
            else None
        ),
        dislikes=dislikes,
        reactions=reaction_counts,
        original_url=original_url,
        provider_payload_hash=payload_hash(source, asset.ticker, item),
        provider_run_id=provider_run_id,
        source_metadata=dict(item),
    )


def actor_input_error(source: str, item: dict[str, Any]) -> str | None:
    if source == "naver" and item.get("type") == "notice":
        code = str(item.get("code") or "")
        if code == "source_error":
            return "Naver returned a source_error notice"
        if code == "invalid_input":
            return "Naver rejected a configured stock code"
    return None
