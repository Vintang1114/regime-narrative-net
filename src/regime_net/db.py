"""DuckDB storage layer.

Every timestamp is stored as a naive ``TIMESTAMP`` in **UTC**.

Rules that keep walk-forward evaluations free of look-ahead bias:

* ``news_events`` keeps two clocks. ``published_at`` is when the source says the
  article came out. ``ingested_at`` is when *our* system first saw it. A strict
  point-in-time query needs both to be ``<= as_of``.
* ``ingested_at`` is first-write-wins: re-ingesting an article never moves it.
* ``sentiment_signals.available_at`` is the earliest moment a signal could have
  existed live. Models may join on it only, never on ``published_at``.
* ``llm_cache`` is keyed by ``sha256(model, prompt_version, article_id)``, so a
  rerun returns the same LLM output byte for byte and spends no tokens.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

SCHEMA_VERSION = 2

DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key   VARCHAR PRIMARY KEY,
        value VARCHAR NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS prices (
        symbol      VARCHAR   NOT NULL,
        ts          TIMESTAMP NOT NULL,          -- bar timestamp (UTC; daily bars = 00:00)
        open        DOUBLE,
        high        DOUBLE,
        low         DOUBLE,
        close       DOUBLE,
        adj_close   DOUBLE    NOT NULL,
        volume      BIGINT,
        source      VARCHAR   NOT NULL,
        ingested_at TIMESTAMP NOT NULL,
        PRIMARY KEY (symbol, ts)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS news_events (
        article_id   VARCHAR   PRIMARY KEY,      -- stable id (e.g. sha256 of source+url)
        source       VARCHAR   NOT NULL,
        url          VARCHAR,
        title        VARCHAR   NOT NULL,
        body         VARCHAR,
        symbols      VARCHAR[],                  -- tickers the article is tagged with
        published_at TIMESTAMP NOT NULL,         -- source-reported publication time
        ingested_at  TIMESTAMP NOT NULL,         -- first time OUR pipeline saw it
        content_hash VARCHAR   NOT NULL,
        CHECK (ingested_at >= published_at - INTERVAL 1 DAY)  -- catches clock/timezone bugs
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sentiment_signals (
        article_id       VARCHAR   NOT NULL,
        symbol           VARCHAR   NOT NULL,
        model            VARCHAR   NOT NULL,
        prompt_version   VARCHAR   NOT NULL,
        sentiment        DOUBLE    NOT NULL CHECK (sentiment BETWEEN -1 AND 1),
        confidence       DOUBLE    NOT NULL CHECK (confidence BETWEEN 0 AND 1),
        regime_relevance DOUBLE    CHECK (regime_relevance BETWEEN 0 AND 1),
        narrative        VARCHAR,
        critique         VARCHAR,                -- optional devil's-advocate output
        available_at     TIMESTAMP NOT NULL,     -- max(published_at, ingested_at) + embargo
        created_at       TIMESTAMP NOT NULL,
        PRIMARY KEY (article_id, symbol, model, prompt_version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS llm_cache (
        cache_key      VARCHAR   PRIMARY KEY,    -- sha256(model, prompt_version, article_id)
        model          VARCHAR   NOT NULL,
        prompt_version VARCHAR   NOT NULL,
        article_id     VARCHAR   NOT NULL,
        response_json  VARCHAR   NOT NULL,
        input_tokens   INTEGER,
        output_tokens  INTEGER,
        created_at     TIMESTAMP NOT NULL,
        model_version  VARCHAR,                  -- the version the provider says answered
        UNIQUE (model, prompt_version, article_id)
    )
    """,
    # Databases made before schema version 2 lack this column.
    "ALTER TABLE llm_cache ADD COLUMN IF NOT EXISTS model_version VARCHAR",
    """
    CREATE TABLE IF NOT EXISTS llm_failures (
        cache_key      VARCHAR   PRIMARY KEY,    -- same key as llm_cache
        model          VARCHAR   NOT NULL,
        prompt_version VARCHAR   NOT NULL,
        article_id     VARCHAR   NOT NULL,
        attempts       INTEGER   NOT NULL,
        error          VARCHAR   NOT NULL,
        model_version  VARCHAR,
        input_tokens   INTEGER,
        output_tokens  INTEGER,
        created_at     TIMESTAMP NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id       VARCHAR   PRIMARY KEY,
        kind         VARCHAR   NOT NULL,         -- 'baseline', 'narrative', 'walk_forward', ...
        status       VARCHAR   NOT NULL,         -- 'running' | 'ok' | 'failed'
        started_at   TIMESTAMP NOT NULL,
        finished_at  TIMESTAMP,
        git_sha      VARCHAR,
        config_json  VARCHAR   NOT NULL,
        train_end    DATE,
        test_start   DATE,
        metrics_json VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS news_batches (
        source           VARCHAR   NOT NULL,     -- archive the file came from, e.g. 'gdelt'
        batch_ts         TIMESTAMP NOT NULL,
        status           VARCHAR   NOT NULL,     -- 'ok' | 'missing'
        file_modified_at TIMESTAMP,              -- the archive's own Last-Modified time
        n_records        INTEGER   NOT NULL,
        n_matched        INTEGER   NOT NULL,
        filter_version   VARCHAR   NOT NULL,
        fetched_at       TIMESTAMP NOT NULL,     -- when we really downloaded it
        PRIMARY KEY (source, batch_ts)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS suspect_days (
        date   DATE    NOT NULL,                 -- bar date that failed the refresh guard
        symbol VARCHAR NOT NULL,
        reason VARCHAR NOT NULL,                 -- see regime_net.quality
        PRIMARY KEY (date, symbol, reason)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_news_published ON news_events (published_at)",
    "CREATE INDEX IF NOT EXISTS idx_signals_available ON sentiment_signals (available_at)",
)

TABLES: tuple[str, ...] = (
    "prices", "news_events", "sentiment_signals", "llm_cache", "llm_failures", "runs", "news_batches",
    "suspect_days",
)


def utcnow() -> datetime:
    """Current UTC time as a naive datetime, the form every table stores."""
    return datetime.now(UTC).replace(tzinfo=None)


def to_utc_naive(values: Any) -> pd.Series:
    """Parse timestamps and turn them into naive UTC. Naive input is taken to be UTC already."""
    return pd.to_datetime(pd.Series(values), utc=True).dt.tz_convert(None)


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] = ()) -> tuple | None:
    """Return the first row, fully draining the result.

    DuckDB 2.x locks a connection while a result is only partly fetched, so ``fetchone()``
    on its own would block the next statement.
    """
    rows = con.execute(sql, list(params)).fetchall()
    return rows[0] if rows else None


# --------------------------------------------------------------------------- connection


def connect(path: str | Path = ":memory:", *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection. Writable connections also get the schema created."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    if not read_only:
        init_schema(con)
    return con


def open_for_writing(path: str | Path, attempts: int = 20) -> duckdb.DuckDBPyConnection:
    """Open the database for writing, waiting briefly if something else is reading it."""
    for attempt in range(attempts):
        try:
            return connect(path)
        except duckdb.IOException:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)
    raise AssertionError("unreachable")


def init_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Create every table and index. Safe to call more than once."""
    for stmt in DDL:
        con.execute(stmt)
    con.execute(
        "INSERT OR REPLACE INTO schema_meta VALUES ('schema_version', ?)", [str(SCHEMA_VERSION)]
    )


# --------------------------------------------------------------------------- prices

_PRICE_COLS = ("symbol", "ts", "open", "high", "low", "close", "adj_close", "volume", "source")


def upsert_prices(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """Insert or replace price bars. ``df`` must hold the columns in ``_PRICE_COLS``."""
    missing = set(_PRICE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"prices frame missing columns: {sorted(missing)}")
    frame = df.loc[:, list(_PRICE_COLS)].copy()
    frame["ts"] = to_utc_naive(frame["ts"]).values
    frame["ingested_at"] = utcnow()
    con.register("_prices_in", frame)
    try:
        con.execute(
            f"INSERT OR REPLACE INTO prices ({', '.join((*_PRICE_COLS, 'ingested_at'))}) "
            f"SELECT {', '.join((*_PRICE_COLS, 'ingested_at'))} FROM _prices_in"
        )
    finally:
        con.unregister("_prices_in")
    return len(frame)


def load_log_returns(
    con: duckdb.DuckDBPyConnection,
    symbols: Sequence[str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Wide frame of daily log returns (index = ts, columns = symbols).

    Rows with any missing symbol are dropped, so every window DMD sees is complete.
    """
    query = "SELECT symbol, ts, adj_close FROM prices WHERE 1=1"
    params: list[Any] = []
    if symbols:
        query += f" AND symbol IN ({', '.join('?' for _ in symbols)})"
        params.extend(symbols)
    if start is not None:
        query += " AND ts >= ?"
        params.append(start)
    if end is not None:
        query += " AND ts <= ?"
        params.append(end)
    long = con.execute(query + " ORDER BY ts", params).df()
    if long.empty:
        return pd.DataFrame()
    wide = long.pivot(index="ts", columns="symbol", values="adj_close").sort_index()
    return np.log(wide).diff().dropna(how="any")


# --------------------------------------------------------------------------- news


def make_article_id(source: str, url_or_title: str) -> str:
    """Deterministic article id from where it came from."""
    return hashlib.sha256(f"{source}\x1f{url_or_title}".encode()).hexdigest()[:32]


def content_hash(title: str, body: str | None) -> str:
    return hashlib.sha256(f"{title}\x1f{body or ''}".encode()).hexdigest()


def insert_news(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """Insert news events with first-write-wins semantics; returns how many rows are new.

    An article already in the table keeps its original ``ingested_at``.
    Overwriting it would quietly let a later run backdate what the system "knew".
    """
    required = {"article_id", "source", "title", "published_at"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"news frame missing columns: {sorted(missing)}")
    frame = df.copy()
    for col in ("url", "body"):
        if col not in frame:
            frame[col] = None
    if "symbols" not in frame:
        frame["symbols"] = [[] for _ in range(len(frame))]
    frame["published_at"] = to_utc_naive(frame["published_at"]).values
    frame["ingested_at"] = (
        to_utc_naive(frame["ingested_at"]).values if "ingested_at" in frame else utcnow()
    )
    frame["content_hash"] = [content_hash(t, b) for t, b in zip(frame["title"], frame["body"], strict=True)]

    cols = (
        "article_id", "source", "url", "title", "body", "symbols",
        "published_at", "ingested_at", "content_hash",
    )
    count_sql = "SELECT count(*) FROM news_events"
    before = fetch_one(con, count_sql)[0]
    con.register("_news_in", frame.loc[:, list(cols)])
    try:
        con.execute(
            f"INSERT INTO news_events ({', '.join(cols)}) "
            f"SELECT {', '.join(cols)} FROM _news_in ON CONFLICT DO NOTHING"
        )
    finally:
        con.unregister("_news_in")
    return fetch_one(con, count_sql)[0] - before


def news_as_of(
    con: duckdb.DuckDBPyConnection,
    as_of: datetime,
    *,
    lookback: timedelta = timedelta(days=7),
    embargo_minutes: int = 0,
) -> pd.DataFrame:
    """Point-in-time view of the news: the articles a live system would have had at ``as_of``.

    An article counts only once it was both published and ingested by ``as_of - embargo``.
    """
    cutoff = as_of - timedelta(minutes=embargo_minutes)
    return con.execute(
        """
        SELECT * FROM news_events
        WHERE published_at <= ? AND ingested_at <= ? AND published_at > ?
        ORDER BY published_at
        """,
        [cutoff, cutoff, as_of - lookback],
    ).df()


# --------------------------------------------------------------------------- llm cache


def make_cache_key(model: str, prompt_version: str, article_id: str) -> str:
    """Hash of ``(model, prompt_version, article_id)``; the ``llm_cache`` primary key."""
    payload = "\x1f".join((model, prompt_version, article_id))
    return hashlib.sha256(payload.encode()).hexdigest()


def get_cached_response(con: duckdb.DuckDBPyConnection, cache_key: str) -> str | None:
    row = fetch_one(con, "SELECT response_json FROM llm_cache WHERE cache_key = ?", [cache_key])
    return row[0] if row else None


def put_cached_response(
    con: duckdb.DuckDBPyConnection,
    *,
    model: str,
    prompt_version: str,
    article_id: str,
    response_json: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    model_version: str | None = None,
) -> str:
    """Store a validated LLM response. An existing entry is never overwritten."""
    key = make_cache_key(model, prompt_version, article_id)
    con.execute(
        """
        INSERT INTO llm_cache (cache_key, model, prompt_version, article_id, response_json,
                               input_tokens, output_tokens, created_at, model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT DO NOTHING
        """,
        [key, model, prompt_version, article_id, response_json,
         input_tokens, output_tokens, utcnow(), model_version],
    )
    return key


# --------------------------------------------------------------------------- runs


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def start_run(
    con: duckdb.DuckDBPyConnection,
    kind: str,
    config: dict[str, Any],
    *,
    train_end: Any = None,
    test_start: Any = None,
) -> str:
    """Record that an experiment has started and return its ``run_id``."""
    run_id = uuid.uuid4().hex
    con.execute(
        "INSERT INTO runs VALUES (?, ?, 'running', ?, NULL, ?, ?, ?, ?, NULL)",
        [run_id, kind, utcnow(), _git_sha(), json.dumps(config, sort_keys=True, default=str),
         train_end, test_start],
    )
    return run_id


def _json_safe(obj: Any) -> Any:
    """Turn NaN/inf into None and numpy scalars into plain Python types, so the JSON stays strict."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def finish_run(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    metrics: dict[str, Any],
    *,
    status: str = "ok",
    train_end: Any = None,
    test_start: Any = None,
) -> None:
    """Close a run. ``train_end`` / ``test_start`` overwrite the start values only when given."""
    con.execute(
        """
        UPDATE runs SET status = ?, finished_at = ?, metrics_json = ?,
               train_end = COALESCE(?, train_end), test_start = COALESCE(?, test_start)
        WHERE run_id = ?
        """,
        [status, utcnow(),
         json.dumps(_json_safe(metrics), sort_keys=True, default=str, allow_nan=False),
         train_end, test_start, run_id],
    )
