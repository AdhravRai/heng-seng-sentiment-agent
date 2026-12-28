
import pytest

from heng_seng_agent.social_relevance import (
    RelevanceStatus,
    classify_social_relevance,
)


@pytest.mark.parametrize(
    "text",
    [
        "Samsung Electronics earnings forecast and buy rating.",
        "SK하이닉스, AI·반도체 산업에 100억 달러 투자",
        "삼성전자 실적 발표 및 영업이익 전망",
        "Alibaba and Tencent want to reduce memory purchases.",
        "Tencent and Alibaba committed to purchase AI chips.",
        "삼성전자 공급망 관련 계약 체결",
        "Alibaba stock rises after the announcement.",
        "หุ้น Tencent และ Alibaba มีความน่าสนใจ",
    ],
)
def test_financial_company_discussions_are_relevant(text):
    result = classify_social_relevance(text)
    assert result.status == RelevanceStatus.RELEVANT


@pytest.mark.parametrize(
    "text",
    [
        "Download the installer from Tencent CDN.",
        "Repository: tencent/Hy4.1-flash",
        "Alibaba was named defendant in a lawsuit.",
        "The post mentions Tencent Android app.",
    ],
)
def test_incidental_mentions_are_irrelevant(text):
    result = classify_social_relevance(text)
    assert result.status == RelevanceStatus.IRRELEVANT


def test_indirect_company_relationship_requires_review():
    result = classify_social_relevance(
        "Alibaba customer used a chip designed by the company."
    )
    assert result.status == RelevanceStatus.REVIEW


def test_company_mention_without_financial_context_requires_review():
    result = classify_social_relevance(
        "Alibaba T-Head developed a new chip."
    )
    assert result.status == RelevanceStatus.REVIEW


def test_empty_text_is_irrelevant():
    result = classify_social_relevance("")
    assert result.status == RelevanceStatus.IRRELEVANT

