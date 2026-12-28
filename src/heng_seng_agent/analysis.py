from __future__ import annotations
import json
import hashlib
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Callable

from pydantic import ValidationError

from heng_seng_agent.config.assets import ASSET_BY_TICKER, ASSETS
from heng_seng_agent.domain.models import (
    AnalysisRecordType,
    DailySentimentAggregate,
    Exchange,
    FinancialAnalysis,
    FinancialIntelligence,
    FinancialSentimentLabel,
    MarketDirection,
    SentimentPrediction,
    SourceStatus,
)
from heng_seng_agent.ingestion.repository import IngestionRepository
from heng_seng_agent.nlp.intelligence import (
    extract_financial_intelligence,
    match_asset_mentions,
)
from heng_seng_agent.nlp.sentiment import (
    SentimentClassifier,
    select_sentiment_classifier,
)

from heng_seng_agent.social_relevance import (
    RelevanceStatus,
    classify_social_relevance,
)

MAX_ENGAGEMENT_WEIGHT = 2.0


@dataclass(frozen=True)
class AnalysisRunResult:
    status: SourceStatus
    analysis_scope: str
    model_name: str
    source_records_seen: int
    analysis_rows_written: int
    skipped_missing_text: int
    aggregates_written: int
    fallback_notice: str | None
    errors: tuple[str, ...]


@dataclass(frozen=True)
class _SourceRecord:
    record_type: AnalysisRecordType
    source_id: str
    ticker: str
    source: str
    published_at: object
    text: str
    associated_tickers: tuple[str, ...]
    views: int | None = None
    likes: int | None = None
    comments: int | None = None
    reposts: int | None = None


@dataclass
class _AggregateValues:
    exchange: Exchange
    ticker: str
    source: str
    analysis_date: date
    record_count: int = 0
    weighted_score: float = 0.0
    weighted_confidence: float = 0.0
    total_weight: float = 0.0


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_published_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Publication timestamp must be a string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Publication timestamp is invalid") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Publication timestamp must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def engagement_weight(
    views: int | None,
    likes: int | None,
    comments: int | None,
    reposts: int | None,
) -> float:
    metrics = (views, likes, comments, reposts)
    if all(value is None for value in metrics):
        return 1.0
    normalized = tuple(max(0, int(value or 0)) for value in metrics)
    engagement = (
        normalized[0]
        + normalized[1] * 3
        + normalized[2] * 5
        + normalized[3] * 8
    )
    return min(1.0 + math.log1p(engagement) / 10.0, MAX_ENGAGEMENT_WEIGHT)


def analyze_sentiment(
    connection: sqlite3.Connection,
    *,
    model_path: str | None = None,
    classifier: SentimentClassifier | None = None,
    include_intelligence: bool = True,
    clock: Callable[[], datetime] = _utc_now,
    llm_api_key: str | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
) -> AnalysisRunResult:
    fallback_notice = None
    if classifier is None:
        selection = select_sentiment_classifier(
            model_path,
            llm_api_key=llm_api_key,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
        )
        classifier = selection.classifier
        fallback_notice = selection.fallback_notice

    analyzed_at = clock()
    if analyzed_at.tzinfo is None or analyzed_at.utcoffset() is None:
        raise ValueError("Analysis clock must return a timezone-aware datetime")
    analyzed_at = analyzed_at.astimezone(timezone.utc)

    records = _load_source_records(connection)
    analyses: list[FinancialAnalysis] = []
    errors: list[str] = []
    skipped_missing_text = 0

    for record in records:
        if not record.text.strip():
            skipped_missing_text += 1
            continue

        try:
            # Validate timestamps before relevance filtering so malformed
            # records are still reported as analysis errors.
            published_at = _parse_published_at(record.published_at)

            if record.record_type == AnalysisRecordType.SOCIAL:
                relevance = classify_social_relevance(record.text)

                _persist_social_relevance(
                    connection,
                    record.source_id,
                    relevance.status.value,
                    relevance.reason,
                )

                # Only confidently irrelevant posts are excluded.
                # Review posts remain analyzable to avoid false negatives.
                if relevance.status == RelevanceStatus.IRRELEVANT:
                    continue

            sentiment = classifier.classify(record.text)

            intelligence = (
                extract_financial_intelligence(record.text)
                if include_intelligence
                else FinancialIntelligence(
                    direction=MarketDirection.NEUTRAL,
                    direction_confidence=0.0,
                    extraction_confidence=0.0,
                )
            )

            tickers = _associated_tickers(record)

            for ticker in tickers:
                analyses.append(
                    _build_analysis(
                        record=record,
                        ticker=ticker,
                        published_at=published_at,
                        analyzed_at=analyzed_at,
                        sentiment=sentiment,
                        intelligence=intelligence,
                    )
                )

        except (ValueError, ValidationError) as exc:
            errors.append(
                f"{record.record_type.value}:{record.source_id}: {exc}"
            )


    if getattr(classifier, "fallback_reason", None):
        fallback_notice = (
            "LLM provider failed during this run "
            f"({classifier.fallback_reason}); remaining records used "
            "financial-lexicon-v1."
        )

    repository = IngestionRepository(connection)
    with connection:
        written = repository.persist_financial_analyses(analyses)
        aggregates = _compute_aggregates(connection)
        aggregate_count = repository.replace_daily_sentiment_aggregates(aggregates)

    if not records:
        status = SourceStatus.NOT_COLLECTED
    elif errors or skipped_missing_text:
        status = SourceStatus.PARTIAL
    elif not analyses:
        status = SourceStatus.NOT_COLLECTED
    else:
        status = SourceStatus.AVAILABLE
    return AnalysisRunResult(
        status=status,
        analysis_scope="all" if include_intelligence else "sentiment",
        model_name=classifier.model_name,
        source_records_seen=len(records),
        analysis_rows_written=written,
        skipped_missing_text=skipped_missing_text,
        aggregates_written=aggregate_count,
        fallback_notice=fallback_notice,
        errors=tuple(errors),
    )
def _persist_social_relevance(
    connection: sqlite3.Connection,
    post_id: str,
    status: str,
    reason: str,
) -> None:
    row = connection.execute(
        """
        SELECT source_metadata_json
        FROM social_posts
        WHERE post_id = ?
        """,
        (post_id,),
    ).fetchone()

    if row is None:
        return

    try:
        metadata = json.loads(row["source_metadata_json"] or "{}")
    except (TypeError, ValueError):
        metadata = {}

    if not isinstance(metadata, dict):
        metadata = {}

    metadata["relevance"] = {
        "status": status,
        "reason": reason,
        "classifier": "social-relevance-v1",
    }

    connection.execute(
        """
        UPDATE social_posts
        SET source_metadata_json = ?
        WHERE post_id = ?
        """,
        (
            json.dumps(metadata, sort_keys=True, ensure_ascii=False),
            post_id,
        ),
    )

def _load_source_records(connection: sqlite3.Connection) -> list[_SourceRecord]:
    records: list[_SourceRecord] = []
    social_rows = connection.execute(
        """
        SELECT post_id, ticker, source, published_at_utc, title, text,
            views, likes, comments, reposts
        FROM social_posts
        ORDER BY published_at_utc, post_id
        """
    ).fetchall()
    for row in social_rows:
        records.append(
            _SourceRecord(
                record_type=AnalysisRecordType.SOCIAL,
                source_id=row["post_id"],
                ticker=row["ticker"],
                source=row["source"],
                published_at=row["published_at_utc"],
                text=_join_text(row["title"], row["text"]),
                associated_tickers=(row["ticker"],),
                views=row["views"],
                likes=row["likes"],
                comments=row["comments"],
                reposts=row["reposts"],
            )
        )

    news_rows = connection.execute(
        """
        SELECT article.article_id, article.ticker, article.source,
            article.published_at_utc, article.headline, article.article_text,
            article.summary, association.ticker AS associated_ticker
        FROM news_articles AS article
        LEFT JOIN news_article_assets AS association
            ON association.article_id = article.article_id
        ORDER BY article.published_at_utc, article.article_id, association.ticker
        """
    ).fetchall()
    news_records: dict[str, _SourceRecord] = {}
    news_associations: dict[str, set[str]] = defaultdict(set)
    for row in news_rows:
        article_id = row["article_id"]
        if article_id not in news_records:
            article_text = next(
                (
                    value
                    for value in (row["article_text"], row["summary"])
                    if isinstance(value, str) and value.strip()
                ),
                "",
            )
            news_records[article_id] = _SourceRecord(
                record_type=AnalysisRecordType.NEWS,
                source_id=article_id,
                ticker=row["ticker"],
                source=row["source"],
                published_at=row["published_at_utc"],
                text=_join_text(row["headline"], article_text),
                associated_tickers=(),
            )
        news_associations[article_id].add(row["ticker"])
        if row["associated_ticker"]:
            news_associations[article_id].add(row["associated_ticker"])

    for article_id, record in news_records.items():
        records.append(
            _SourceRecord(
                record_type=record.record_type,
                source_id=record.source_id,
                ticker=record.ticker,
                source=record.source,
                published_at=record.published_at,
                text=record.text,
                associated_tickers=tuple(sorted(news_associations[article_id])),
            )
        )
    return records


def _join_text(*parts: object) -> str:
    return "\n".join(
        str(part).strip()
        for part in parts
        if isinstance(part, str) and part.strip()
    )


def _associated_tickers(record: _SourceRecord) -> tuple[str, ...]:
    tickers = {
        ticker
        for ticker in (*record.associated_tickers, record.ticker)
        if ticker in ASSET_BY_TICKER
    }


    if record.record_type == AnalysisRecordType.SOCIAL:
        return tuple(
            ticker for ticker in ASSET_BY_TICKER if ticker in tickers
        )

    tickers.update(
        asset.ticker for asset in match_asset_mentions(record.text, ASSETS)
    )
    return tuple(
        ticker for ticker in ASSET_BY_TICKER if ticker in tickers
    )


def _build_analysis(
    *,
    record: _SourceRecord,
    ticker: str,
    published_at: datetime,
    analyzed_at: datetime,
    sentiment: SentimentPrediction,
    intelligence: FinancialIntelligence,
) -> FinancialAnalysis:
    content_hash = hashlib.sha256(
        f"{sentiment.model_name}\0{record.text}".encode("utf-8")
    ).hexdigest()
    analysis_id = hashlib.sha256(
        f"{record.record_type.value}\0{record.source_id}\0{ticker}".encode("utf-8")
    ).hexdigest()
    asset = ASSET_BY_TICKER[ticker]
    return FinancialAnalysis(
        analysis_id=analysis_id,
        record_type=record.record_type,
        source_id=record.source_id,
        ticker=ticker,
        exchange=asset.exchange,
        source=record.source,
        published_at_utc=published_at,
        analyzed_at_utc=analyzed_at,
        input_hash=content_hash,
        sentiment_label=sentiment.label,
        sentiment_confidence=sentiment.confidence,
        sentiment_score=sentiment.score,
        direction=intelligence.direction,
        direction_confidence=intelligence.direction_confidence,
        trading_stance=intelligence.trading_stance,
        stance_evidence=intelligence.stance_evidence,
        support_level=intelligence.support_level,
        support_currency=intelligence.support_currency,
        support_evidence=intelligence.support_evidence,
        resistance_level=intelligence.resistance_level,
        resistance_currency=intelligence.resistance_currency,
        resistance_evidence=intelligence.resistance_evidence,
        evidence_text=record.text,
        extraction_confidence=intelligence.extraction_confidence,
        model_name=sentiment.model_name,
    )


def _compute_aggregates(
    connection: sqlite3.Connection,
) -> list[DailySentimentAggregate]:
    rows = connection.execute(
        """
        SELECT analysis.ticker, asset.exchange, analysis.source,
            analysis.published_at_utc, analysis.sentiment_label,
            analysis.sentiment_score, analysis.sentiment_confidence,
            social.views, social.likes, social.comments, social.reposts
        FROM financial_analyses AS analysis
        JOIN assets AS asset ON asset.ticker = analysis.ticker
        LEFT JOIN social_posts AS social
            ON analysis.record_type = 'social'
            AND social.post_id = analysis.source_id
        """
    ).fetchall()
    groups: dict[tuple[str, str, str, str], _AggregateValues] = {}
    for row in rows:
        published_at = _parse_published_at(row["published_at_utc"])
        analysis_date = published_at.date()
        key = (
            row["ticker"],
            row["exchange"],
            row["source"],
            analysis_date.isoformat(),
        )
        aggregate = groups.setdefault(
            key,
            _AggregateValues(
                ticker=row["ticker"],
                exchange=Exchange(row["exchange"]),
                source=row["source"],
                analysis_date=analysis_date,
            ),
        )
        weight = engagement_weight(
            row["views"],
            row["likes"],
            row["comments"],
            row["reposts"],
        )
        aggregate.record_count += 1
        aggregate.weighted_score += row["sentiment_score"] * weight
        aggregate.weighted_confidence += row["sentiment_confidence"] * weight
        aggregate.total_weight += weight

    result: list[DailySentimentAggregate] = []
    for aggregate in groups.values():
        average_score = aggregate.weighted_score / aggregate.total_weight
        average_confidence = (
            aggregate.weighted_confidence / aggregate.total_weight
        )
        if average_score >= 0.15:
            label = FinancialSentimentLabel.POSITIVE
        elif average_score <= -0.15:
            label = FinancialSentimentLabel.NEGATIVE
        else:
            label = FinancialSentimentLabel.NEUTRAL
        result.append(
            DailySentimentAggregate(
                ticker=aggregate.ticker,
                exchange=aggregate.exchange,
                source=aggregate.source,
                analysis_date=aggregate.analysis_date,
                record_count=aggregate.record_count,
                sentiment_label=label,
                average_sentiment_score=average_score,
                average_confidence=average_confidence,
                total_weight=aggregate.total_weight,
            )
        )
    return sorted(
        result,
        key=lambda item: (
            item.analysis_date,
            item.ticker,
            item.source,
        ),
    )
