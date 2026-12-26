from __future__ import annotations

import re
from collections import defaultdict

from heng_seng_agent.config.assets import ASSETS
from heng_seng_agent.domain.models import (
    Asset,
    FinancialIntelligence,
    MarketDirection,
    TradingStance,
)


_DIRECTION_PATTERNS = {
    MarketDirection.BULLISH: re.compile(
        r"\b(?:bullish|uptrend|upside|rally|rallies|rise|rising|"
        r"rebound|outperform|higher price|go up|move up)\b",
        re.IGNORECASE,
    ),
    MarketDirection.BEARISH: re.compile(
        r"\b(?:bearish|downtrend|downside|sell-off|decline|declining|"
        r"fall|falling|drop|dropping|crash|underperform|lower price|"
        r"go down|move down)\b",
        re.IGNORECASE,
    ),
}

_STANCE_PATTERNS = {
    TradingStance.LONG: re.compile(
        r"\b(?:buy|buying|long|accumulate|accumulating|overweight)\b",
        re.IGNORECASE,
    ),
    TradingStance.SHORT: re.compile(
        r"\b(?:short|sell|selling|underweight|reduce|reducing)\b",
        re.IGNORECASE,
    ),
    TradingStance.HOLD: re.compile(
        r"\b(?:hold|maintain|maintaining)\b",
        re.IGNORECASE,
    ),
    TradingStance.AVOID: re.compile(
        r"\b(?:avoid|stay away|do not invest|no position)\b",
        re.IGNORECASE,
    ),
}

_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|no|isn't|aren't|don't|doesn't|didn't)\b",
    re.IGNORECASE,
)
_LEVEL_PATTERN = (
    r"\b{label}(?:\s+level)?\b\s*(?:is|at|near|around|of|:|=)?\s*"
    r"(?P<currency_prefix>HKD|KRW|USD|₩|HK\$|US\$|\$)?\s*"
    r"(?P<value>\d+(?:,\d{3})*(?:\.\d+)?)(?!\d|,\d)"
    r"\s*(?P<currency_suffix>HKD|KRW|USD|₩|HK\$|US\$|\$)?"
)


def _not_negated(text: str, match: re.Match[str]) -> bool:
    context = text[max(0, match.start() - 32):match.start()]
    context = re.split(r"[.!?;\n]", context)[-1]
    return _NEGATION_PATTERN.search(context) is None


def _matching_alias(text: str, alias: str, ticker_alias: bool) -> bool:
    escaped = re.escape(alias)
    if ticker_alias:
        pattern = rf"(?<![A-Z0-9]){escaped}(?![A-Z0-9])"
        return re.search(pattern, text, re.IGNORECASE) is not None
    pattern = rf"(?<!\w){escaped}(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def match_asset_mentions(
    text: str,
    assets: tuple[Asset, ...] = ASSETS,
) -> tuple[Asset, ...]:
    aliases: dict[str, set[str]] = defaultdict(set)
    for asset in assets:
        names = {asset.name}
        tickers = {asset.ticker, asset.provider_symbol}
        if asset.discussion_code:
            tickers.add(asset.discussion_code)
        for alias in names | tickers:
            normalized = alias.casefold()
            aliases[normalized].add(asset.ticker)

    matches: set[str] = set()
    for normalized, tickers in aliases.items():
        if len(tickers) != 1:
            continue
        ticker = next(iter(tickers))
        asset = next(item for item in assets if item.ticker == ticker)
        is_ticker = normalized in {
            asset.ticker.casefold(),
            asset.provider_symbol.casefold(),
            (asset.discussion_code or "").casefold(),
        }
        if _matching_alias(text, normalized, is_ticker):
            matches.add(ticker)
    return tuple(asset for asset in assets if asset.ticker in matches)


def extract_financial_intelligence(text: str) -> FinancialIntelligence:
    matched_directions = {
        direction
        for direction, pattern in _DIRECTION_PATTERNS.items()
        if any(_not_negated(text, match) for match in pattern.finditer(text))
    }
    if len(matched_directions) == 1:
        direction = next(iter(matched_directions))
        direction_confidence = 0.8
    else:
        direction = MarketDirection.NEUTRAL
        direction_confidence = 0.55 if matched_directions else 0.5

    stance_matches: dict[TradingStance, str] = {}
    for stance, pattern in _STANCE_PATTERNS.items():
        for match in pattern.finditer(text):
            if _not_negated(text, match):
                stance_matches.setdefault(stance, match.group(0))
    stance = next(iter(stance_matches)) if len(stance_matches) == 1 else None

    support_level, support_currency, support_evidence = _extract_level(text, "support")
    resistance_level, resistance_currency, resistance_evidence = _extract_level(
        text,
        "resistance",
    )
    explicit_count = sum(
        (
            len(matched_directions) == 1,
            stance is not None,
            support_level is not None,
            resistance_level is not None,
        )
    )
    extraction_confidence = 0.85 if explicit_count else 0.5

    return FinancialIntelligence(
        direction=direction,
        direction_confidence=direction_confidence,
        trading_stance=stance,
        stance_evidence=stance_matches.get(stance) if stance is not None else None,
        support_level=support_level,
        support_currency=support_currency,
        support_evidence=support_evidence,
        resistance_level=resistance_level,
        resistance_currency=resistance_currency,
        resistance_evidence=resistance_evidence,
        extraction_confidence=extraction_confidence,
    )


def _extract_level(
    text: str,
    label: str,
) -> tuple[float | None, str | None, str | None]:
    pattern = re.compile(
        _LEVEL_PATTERN.replace("{label}", label),
        re.IGNORECASE,
    )
    matches = [
        match
        for match in pattern.finditer(text)
        if _not_negated(text, match)
        and re.match(
            r"\s*(?:-|–|—|/|to)\s*\d",
            text[match.end():],
            re.IGNORECASE,
        )
        is None
    ]
    values: set[tuple[float, str | None]] = set()
    for match in matches:
        prefix = _currency_code(match.group("currency_prefix"))
        suffix = _currency_code(match.group("currency_suffix"))
        if prefix and suffix and prefix != suffix:
            continue
        values.add(
            (
                float(match.group("value").replace(",", "")),
                prefix or suffix,
            )
        )
    if len(values) != 1:
        return None, None, None
    value, currency = next(iter(values))
    return value, currency, matches[0].group(0).strip()


def _currency_code(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return {
        "hkd": "HKD",
        "hk$": "HKD",
        "krw": "KRW",
        "₩": "KRW",
        "usd": "USD",
        "us$": "USD",
        "$": "USD",
    }[symbol.casefold()]
