
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class RelevanceStatus(StrEnum):
    RELEVANT = "relevant"
    REVIEW = "review"
    IRRELEVANT = "irrelevant"


@dataclass(frozen=True)
class RelevanceResult:
    status: RelevanceStatus
    reason: str


FINANCIAL_SIGNALS = re.compile(
    r"""
    \b(?:stock|stocks|share|shares|equity|ticker|market\s+cap|
    earnings|revenue|profit|loss|forecast|guidance|valuation|
    dividend|buy\s+rating|sell\s+rating|price\s+target|
    acquisition|contract|supply\s+agreement|purchase\s+orders|
    procurement|investment|invests|invested|deal|sales|
    purchase|purchases|supply\s+chain|memory\s+purchases)\b
    |
    \u80a1\u7968|\u80a1\u4ef7|\u80a1\u4efd|\u8425\u6536|\u6536\u5165|
    \u5229\u6da6|\u4e1a\u7ee9|\u8d22\u62a5|\u6295\u8d44|\u6536\u8d2d|
    \u8ba2\u5355|\u91c7\u8d2d|\u4f9b\u5e94\u94fe|\u4f9b\u8d27
    |
    \uc8fc\uac00|\uc8fc\uc2dd|\uc2e4\uc801|\ub9e4\ucd9c|
    \uc601\uc5c5\uc774\uc775|\uacc4\uc57d|\uacf5\uae09\ub9dd|
    \ud22c\uc790|\uc778\uc218|\ubc30\ub2f9|\ubaa9\ud45c\uc8fc\uac00|
    \ub9e4\uc218|\ub9e4\ub3c4|\uad6c\ub9e4
    |
    \u0446\u0435\u043d\u0430|\u0430\u043a\u0446\u0438\u0438|
    \u0434\u043e\u0445\u043e\u0434\w*|\u043f\u0440\u0438\u0431\u044b\u043b\w*|
    \u0438\u043d\u0432\u0435\u0441\u0442\w*|\u0437\u0430\u043a\u0443\u043f\w*
    |
    \u0e2b\u0e38\u0e49\u0e19|\u0e23\u0e32\u0e22\u0e44\u0e14\u0e49|
    \u0e01\u0e33\u0e44\u0e23|\u0e25\u0e07\u0e17\u0e38\u0e19|
    \u0e0b\u0e37\u0e49\u0e2d|\u0e2a\u0e31\u0e0d\u0e0d\u0e32
    """,
    re.IGNORECASE | re.VERBOSE,
)

INCIDENTAL_SIGNALS = re.compile(
    r"""
    \b(?:cdn|github\s+repository|software\s+repository|installer|
    android\s+app|mobile\s+app|application\s+package|
    repository|open\s+weights|named\s+defendant|
    defendant\s+in\s+a\s+lawsuit)\b
    |
    \u88ab\u544a|\u8bc9\u8bbc|\u539f\u544a
    |
    \ud53c\uace0|\uc18c\uc1a1|\ud53c\uc18c
    """,
    re.IGNORECASE | re.VERBOSE,
)

INDIRECT_SIGNALS = re.compile(
    r"""
    \b(?:customer|client|supplier|technology\s+partner|chip\s+designed|
    component\s+used|subsidiary)\b
    |
    \u5ba2\u6237|\u4f9b\u5e94\u5546|\u516c\u53f8
    |
    \uace0\uac1d|\ud611\ub825\uc0ac|\uacf5\uae09\uc5c5\uccb4
    """,
    re.IGNORECASE | re.VERBOSE,
)


def classify_social_relevance(text: str) -> RelevanceResult:
    """Classify whether a company-related social post is financially relevant.

    Entity identification must happen before this function.
    This function does not identify tickers or determine sentiment.
    """
    if not isinstance(text, str) or not text.strip():
        return RelevanceResult(
            RelevanceStatus.IRRELEVANT,
            "empty_text",
        )

    normalized = re.sub(r"https?://\S+", " ", text)
    normalized = re.sub(r"<[^>]+>", " ", normalized)
    normalized = normalized.casefold()

    has_financial_signal = bool(FINANCIAL_SIGNALS.search(normalized))
    has_incidental_signal = bool(INCIDENTAL_SIGNALS.search(normalized))
    has_indirect_signal = bool(INDIRECT_SIGNALS.search(normalized))

    if has_incidental_signal and not has_financial_signal:
        return RelevanceResult(
            RelevanceStatus.IRRELEVANT,
            "incidental_technical_or_legal_reference",
        )

    if has_financial_signal and not has_indirect_signal:
        return RelevanceResult(
            RelevanceStatus.RELEVANT,
            "explicit_financial_or_business_event",
        )

    if has_financial_signal and has_indirect_signal:
        return RelevanceResult(
            RelevanceStatus.REVIEW,
            "financial_signal_with_indirect_company_relationship",
        )

    return RelevanceResult(
        RelevanceStatus.REVIEW,
        "company_mentioned_without_clear_financial_context",
    )
