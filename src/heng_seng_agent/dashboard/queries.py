from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from heng_seng_agent.config.assets import ASSETS, ASSET_BY_TICKER


ANALYSIS_COLUMNS = (
    "analysis_id",
    "record_type",
    "source_id",
    "ticker",
    "exchange",
    "source",
    "published_at_utc",
    "analyzed_at_utc",
    "sentiment_label",
    "sentiment_confidence",
    "sentiment_score",
    "direction",
    "direction_confidence",
    "trading_stance",
    "stance_evidence",
    "support_level",
    "support_currency",
    "support_evidence",
    "resistance_level",
    "resistance_currency",
    "resistance_evidence",
    "extraction_confidence",
    "views",
    "likes",
    "comments",
    "reposts",
)
MARKET_COLUMNS = (
    "ticker",
    "session_date",
    "close",
    "adjusted_close",
    "volume",
    "currency",
    "source",
    "retrieved_at_utc",
)
PREDICTION_COLUMNS = (
    "ticker",
    "status",
    "last_session_date",
    "prediction_session_date",
    "last_observed_price",
    "predicted_return",
    "predicted_next_price",
    "predicted_direction",
    "model_used",
    "feature_set",
    "prediction_timestamp_utc",
    "data_cutoff_utc",
    "evaluation_mae",
    "evaluation_rmse",
    "evaluation_r2",
    "evaluation_directional_accuracy",
    "evaluation_directional_coverage",
    "evaluation_samples",
    "message",
)
PREDICTION_EVALUATION_COLUMNS = (
    "ticker",
    "feature_set",
    "model_name",
    "status",
    "available_samples",
    "evaluation_samples",
    "mae",
    "rmse",
    "r2",
    "directional_accuracy",
    "directional_coverage",
    "selection_samples",
    "selection_mae",
    "selection_rmse",
    "error_message",
)


@dataclass(frozen=True)
class DashboardFilters:
    exchange: str | None = None
    tickers: tuple[str, ...] = ()
    start_date: date | None = None
    end_date: date | None = None
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.exchange not in (None, "HKEX", "KRX"):
            raise ValueError("exchange must be HKEX, KRX, or None")
        unknown_tickers = set(self.tickers).difference(ASSET_BY_TICKER)
        if unknown_tickers:
            raise ValueError(f"Unknown ticker filter: {sorted(unknown_tickers)}")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must not be after end_date")
        if self.exchange and any(
            ASSET_BY_TICKER[ticker].exchange.value != self.exchange
            for ticker in self.tickers
        ):
            raise ValueError("ticker filter contains an asset from another exchange")

    @property
    def selected_tickers(self) -> tuple[str, ...]:
        selected = set(self.tickers)
        return tuple(
            asset.ticker
            for asset in ASSETS
            if (self.exchange is None or asset.exchange.value == self.exchange)
            and (not selected or asset.ticker in selected)
        )


@dataclass(frozen=True)
class DashboardSnapshot:
    asset_registry: pd.DataFrame
    analysis_rows: pd.DataFrame
    comparison_analysis_rows: pd.DataFrame
    market_rows: pd.DataFrame
    social_counts: pd.DataFrame
    news_counts: pd.DataFrame
    social_total_count: int | None
    news_total_count: int | None
    freshness: pd.DataFrame
    table_availability: dict[str, bool]
    prediction_run: dict[str, str] | None
    prediction_rows: pd.DataFrame
    prediction_evaluation_rows: pd.DataFrame


def open_readonly_connection(path: str | Path) -> sqlite3.Connection:
    database_path = Path(path)
    if not database_path.is_file():
        raise FileNotFoundError(f"SQLite database does not exist: {database_path}")
    uri_path = quote(database_path.resolve().as_posix(), safe="/:")
    connection = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row["name"]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def get_source_options(connection: sqlite3.Connection) -> list[str]:
    tables = _table_names(connection)
    available = [
        table
        for table in ("social_posts", "news_articles")
        if table in tables
    ]
    if not available:
        return []
    queries = [
        f"SELECT source FROM {table} WHERE source IS NOT NULL AND source != ''"
        for table in available
    ]
    rows = connection.execute(
        "SELECT DISTINCT source FROM (" + " UNION ".join(queries) + ") ORDER BY source"
    ).fetchall()
    return [row["source"] for row in rows]


def get_date_bounds(
    connection: sqlite3.Connection,
) -> tuple[date, date] | None:
    tables = _table_names(connection)
    date_queries: list[str] = []
    for table, column in (
        ("social_posts", "published_at_utc"),
        ("news_articles", "published_at_utc"),
        ("financial_analyses", "published_at_utc"),
        ("market_observations", "session_date"),
    ):
        if table in tables:
            date_queries.append(
                f"SELECT substr({column}, 1, 10) AS date_value FROM {table}"
            )
    if not date_queries:
        return None
    row = connection.execute(
        "SELECT MIN(date_value) AS first_date, MAX(date_value) AS last_date "
        "FROM (" + " UNION ALL ".join(date_queries) + ") "
        "WHERE date_value IS NOT NULL"
    ).fetchone()
    if row is None or row["first_date"] is None or row["last_date"] is None:
        return None
    try:
        return date.fromisoformat(row["first_date"]), date.fromisoformat(row["last_date"])
    except (TypeError, ValueError):
        return None


def _where_clause(
    filters: DashboardFilters,
    alias: str,
    time_column: str,
    *,
    date_column: bool = False,
    include_sources: bool = True,
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    parameters: list[object] = []
    tickers = filters.selected_tickers
    if not tickers:
        clauses.append("1 = 0")
    else:
        clauses.append(
            f"{alias}.ticker IN ({', '.join('?' for _ in tickers)})"
        )
        parameters.extend(tickers)

    if filters.start_date is not None:
        clauses.append(f"{alias}.{time_column} >= ?")
        if date_column:
            parameters.append(filters.start_date.isoformat())
        else:
            start = datetime.combine(
                filters.start_date,
                time.min,
                tzinfo=timezone.utc,
            )
            parameters.append(start.isoformat(timespec="seconds"))
    if filters.end_date is not None:
        if date_column:
            clauses.append(f"{alias}.{time_column} <= ?")
            parameters.append(filters.end_date.isoformat())
        else:
            end_exclusive = datetime.combine(
                filters.end_date + timedelta(days=1),
                time.min,
                tzinfo=timezone.utc,
            )
            clauses.append(f"{alias}.{time_column} < ?")
            parameters.append(end_exclusive.isoformat(timespec="seconds"))

    if include_sources and filters.sources:
        clauses.append(
            f"{alias}.source IN ({', '.join('?' for _ in filters.sources)})"
        )
        parameters.extend(filters.sources)
    return " AND ".join(clauses), parameters


def query_analysis_rows(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> pd.DataFrame:
    tables = available_tables if available_tables is not None else _table_names(connection)
    if "financial_analyses" not in tables:
        return pd.DataFrame(columns=ANALYSIS_COLUMNS)

    social_columns = (
        "social.views, social.likes, social.comments, social.reposts"
        if "social_posts" in tables
        else "NULL AS views, NULL AS likes, NULL AS comments, NULL AS reposts"
    )
    social_join = (
        "LEFT JOIN social_posts AS social "
        "ON analysis.record_type = 'social' AND social.post_id = analysis.source_id"
        if "social_posts" in tables
        else ""
    )
    where, parameters = _where_clause(
        filters,
        "analysis",
        "published_at_utc",
    )
    return pd.read_sql_query(
        f"""
        SELECT analysis.analysis_id, analysis.record_type, analysis.source_id,
            analysis.ticker, analysis.exchange, analysis.source,
            analysis.published_at_utc, analysis.analyzed_at_utc,
            analysis.sentiment_label, analysis.sentiment_confidence,
            analysis.sentiment_score, analysis.direction,
            analysis.direction_confidence, analysis.trading_stance,
            analysis.stance_evidence, analysis.support_level,
            analysis.support_currency, analysis.support_evidence,
            analysis.resistance_level, analysis.resistance_currency,
            analysis.resistance_evidence, analysis.extraction_confidence,
            {social_columns}
        FROM financial_analyses AS analysis
        {social_join}
        WHERE {where}
        ORDER BY analysis.published_at_utc, analysis.ticker, analysis.source
        """,
        connection,
        params=parameters,
    ).reindex(columns=ANALYSIS_COLUMNS)


def query_market_rows(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> pd.DataFrame:
    tables = available_tables if available_tables is not None else _table_names(connection)
    if "market_observations" not in tables:
        return pd.DataFrame(columns=MARKET_COLUMNS)
    where, parameters = _where_clause(
        filters,
        "market",
        "session_date",
        date_column=True,
        include_sources=False,
    )
    return pd.read_sql_query(
        f"""
        SELECT market.ticker, market.session_date, market.close,
            market.adjusted_close, market.volume, market.currency,
            market.source, market.retrieved_at_utc
        FROM market_observations AS market
        WHERE {where}
        ORDER BY market.ticker, market.session_date, market.source
        """,
        connection,
        params=parameters,
    ).reindex(columns=MARKET_COLUMNS)


def query_social_counts(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> pd.DataFrame:
    tables = available_tables if available_tables is not None else _table_names(connection)
    columns = ("ticker", "social_mentions")
    if "social_posts" not in tables:
        return pd.DataFrame(columns=columns)
    where, parameters = _where_clause(
        filters,
        "social",
        "published_at_utc",
    )
    return pd.read_sql_query(
        f"""
        SELECT social.ticker, COUNT(*) AS social_mentions
        FROM social_posts AS social
        WHERE {where}
        GROUP BY social.ticker
        """,
        connection,
        params=parameters,
    ).reindex(columns=columns)


def query_total_social_count(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> int | None:
    tables = available_tables if available_tables is not None else _table_names(connection)
    if "social_posts" not in tables:
        return None
    where, parameters = _where_clause(
        filters,
        "social",
        "published_at_utc",
    )
    row = connection.execute(
        f"SELECT COUNT(*) AS record_count FROM social_posts AS social WHERE {where}",
        parameters,
    ).fetchone()
    return int(row["record_count"])


def query_news_counts(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> pd.DataFrame:
    tables = available_tables if available_tables is not None else _table_names(connection)
    columns = ("ticker", "news_articles")
    if "news_articles" not in tables:
        return pd.DataFrame(columns=columns)
    associations = (
        """
        SELECT article_id, ticker FROM news_article_assets
        UNION
        SELECT article_id, ticker FROM news_articles
        """
        if "news_article_assets" in tables
        else "SELECT article_id, ticker FROM news_articles"
    )
    where, parameters = _where_clause(
        filters,
        "article",
        "published_at_utc",
    )
    return pd.read_sql_query(
        f"""
        SELECT association.ticker, COUNT(DISTINCT article.article_id) AS news_articles
        FROM news_articles AS article
        JOIN ({associations}) AS association
            ON association.article_id = article.article_id
        WHERE {where.replace('article.ticker', 'association.ticker')}
        GROUP BY association.ticker
        """,
        connection,
        params=parameters,
    ).reindex(columns=columns)


def query_total_news_count(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> int | None:
    tables = available_tables if available_tables is not None else _table_names(connection)
    if "news_articles" not in tables:
        return None
    associations = (
        """
        SELECT article_id, ticker FROM news_article_assets
        UNION
        SELECT article_id, ticker FROM news_articles
        """
        if "news_article_assets" in tables
        else "SELECT article_id, ticker FROM news_articles"
    )
    where, parameters = _where_clause(
        filters,
        "article",
        "published_at_utc",
    )
    where = where.replace("article.ticker", "association.ticker")
    row = connection.execute(
        f"""
        SELECT COUNT(DISTINCT article.article_id) AS record_count
        FROM news_articles AS article
        JOIN ({associations}) AS association
            ON association.article_id = article.article_id
        WHERE {where}
        """,
        parameters,
    ).fetchone()
    return int(row["record_count"])


def query_freshness(
    connection: sqlite3.Connection,
    *,
    available_tables: set[str] | None = None,
) -> pd.DataFrame:
    tables = available_tables if available_tables is not None else _table_names(connection)
    freshness_sources = (
        ("Market", "market_observations", "retrieved_at_utc"),
        ("Social", "social_posts", "collected_at_utc"),
        ("News", "news_articles", "collected_at_utc"),
        ("Analysis", "financial_analyses", "analyzed_at_utc"),
    )
    rows: list[dict[str, object]] = []
    for label, table, timestamp_column in freshness_sources:
        if table not in tables:
            rows.append({
                "source": label,
                "record_count": None,
                "last_updated_utc": None,
                "status": "schema unavailable",
            })
            continue
        result = connection.execute(
            f"SELECT COUNT(*) AS record_count, MAX({timestamp_column}) AS last_updated "
            f"FROM {table}"
        ).fetchone()
        count = int(result["record_count"])
        rows.append({
            "source": label,
            "record_count": count,
            "last_updated_utc": result["last_updated"],
            "status": "available" if count else "no stored records",
        })
    return pd.DataFrame(
        rows,
        columns=("source", "record_count", "last_updated_utc", "status"),
    )


def query_latest_prediction_data(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
    *,
    available_tables: set[str] | None = None,
) -> tuple[dict[str, str] | None, pd.DataFrame, pd.DataFrame]:
    tables = available_tables if available_tables is not None else _table_names(connection)
    required_tables = {
        "prediction_runs",
        "prediction_evaluations",
        "price_predictions",
    }
    empty_predictions = pd.DataFrame(columns=PREDICTION_COLUMNS)
    empty_evaluations = pd.DataFrame(columns=PREDICTION_EVALUATION_COLUMNS)
    if not required_tables.issubset(tables):
        return None, empty_predictions, empty_evaluations

    run = connection.execute(
        """
        SELECT run_id, created_at_utc, data_cutoff_utc, method_version
        FROM prediction_runs
        ORDER BY created_at_utc DESC, run_id DESC
        LIMIT 1
        """
    ).fetchone()
    if run is None:
        return None, empty_predictions, empty_evaluations

    prediction_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(price_predictions)")
    }
    evaluation_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(prediction_evaluations)")
    }
    prediction_coverage = (
        "evaluation_directional_coverage"
        if "evaluation_directional_coverage" in prediction_columns
        else "NULL AS evaluation_directional_coverage"
    )
    evaluation_optional_columns = {
        name: name if name in evaluation_columns else f"NULL AS {name}"
        for name in (
            "directional_coverage",
            "selection_samples",
            "selection_mae",
            "selection_rmse",
        )
    }
    tickers = filters.selected_tickers
    placeholders = ", ".join("?" for _ in tickers)
    prediction_rows = pd.read_sql_query(
        f"""
        SELECT ticker, status, last_session_date, prediction_session_date,
            last_observed_price, predicted_return, predicted_next_price,
            predicted_direction, model_used, feature_set,
            prediction_timestamp_utc, data_cutoff_utc, evaluation_mae,
            evaluation_rmse, evaluation_r2, evaluation_directional_accuracy,
            {prediction_coverage}, evaluation_samples, message
        FROM price_predictions
        WHERE run_id = ? AND ticker IN ({placeholders})
        ORDER BY ticker
        """,
        connection,
        params=(run["run_id"], *tickers),
    ).reindex(columns=PREDICTION_COLUMNS)
    evaluation_rows = pd.read_sql_query(
        f"""
        SELECT ticker, feature_set, model_name, status, available_samples,
            evaluation_samples, mae, rmse, r2, directional_accuracy,
            {evaluation_optional_columns["directional_coverage"]},
            {evaluation_optional_columns["selection_samples"]},
            {evaluation_optional_columns["selection_mae"]},
            {evaluation_optional_columns["selection_rmse"]}, error_message
        FROM prediction_evaluations
        WHERE run_id = ?
            AND ticker IN ({placeholders})
        ORDER BY ticker, feature_set, model_name
        """,
        connection,
        params=(run["run_id"], *tickers),
    ).reindex(columns=PREDICTION_EVALUATION_COLUMNS)
    return (
        {key: str(run[key]) for key in run.keys()},
        prediction_rows,
        evaluation_rows,
    )


def load_dashboard_snapshot(
    connection: sqlite3.Connection,
    filters: DashboardFilters,
) -> DashboardSnapshot:
    tables = _table_names(connection)
    assets = pd.DataFrame.from_records(
        [
            {
                "ticker": asset.ticker,
                "name": asset.name,
                "exchange": asset.exchange.value,
                "currency": asset.currency,
            }
            for asset in ASSETS
            if asset.ticker in filters.selected_tickers
        ],
        columns=("ticker", "name", "exchange", "currency"),
    )
    comparison_filters = DashboardFilters(
        start_date=filters.start_date,
        end_date=filters.end_date,
        sources=filters.sources,
    )
    prediction_run, prediction_rows, prediction_evaluation_rows = (
        query_latest_prediction_data(
            connection,
            filters,
            available_tables=tables,
        )
    )
    return DashboardSnapshot(
        asset_registry=assets,
        analysis_rows=query_analysis_rows(
            connection,
            filters,
            available_tables=tables,
        ),
        comparison_analysis_rows=query_analysis_rows(
            connection,
            comparison_filters,
            available_tables=tables,
        ),
        market_rows=query_market_rows(
            connection,
            filters,
            available_tables=tables,
        ),
        social_counts=query_social_counts(
            connection,
            filters,
            available_tables=tables,
        ),
        news_counts=query_news_counts(
            connection,
            filters,
            available_tables=tables,
        ),
        social_total_count=query_total_social_count(
            connection,
            filters,
            available_tables=tables,
        ),
        news_total_count=query_total_news_count(
            connection,
            filters,
            available_tables=tables,
        ),
        freshness=query_freshness(connection, available_tables=tables),
        table_availability={
            table: table in tables
            for table in (
                "market_observations",
                "social_posts",
                "news_articles",
                "financial_analyses",
            )
        }
        | {
            "price_predictions": {
                "prediction_runs",
                "prediction_evaluations",
                "price_predictions",
            }.issubset(tables)
        },
        prediction_run=prediction_run,
        prediction_rows=prediction_rows,
        prediction_evaluation_rows=prediction_evaluation_rows,
    )
