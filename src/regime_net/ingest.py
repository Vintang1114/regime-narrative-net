"""Load prices and news into DuckDB.

Sources:
* prices from a CSV file (offline, used by tests) or from yfinance (``pip install -e ".[market]"``)
* news from a JSON file holding a list of article objects (Week 3 adds live feeds)

CLI::

    python -m regime_net.ingest prices --yfinance --start 2015-01-01
    python -m regime_net.ingest prices --csv path/to/prices.csv
    python -m regime_net.ingest news   --json path/to/news.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import logging
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from regime_net import db
from regime_net.config import Settings

log = logging.getLogger(__name__)

PRICE_CSV_COLUMNS = ("date", "symbol", "open", "high", "low", "close", "adj_close", "volume")


class NewsEvent(BaseModel):
    """One news article as it arrives. ``ingested_at`` falls back to now when not given."""

    article_id: str | None = None
    source: str
    url: str | None = None
    title: str = Field(min_length=1)
    body: str | None = None
    symbols: list[str] = Field(default_factory=list)
    published_at: datetime
    ingested_at: datetime | None = None

    @field_validator("symbols")
    @classmethod
    def _upper(cls, v: list[str]) -> list[str]:
        return sorted({s.strip().upper() for s in v if s.strip()})

    def resolved_id(self) -> str:
        return self.article_id or db.make_article_id(self.source, self.url or self.title)


# --------------------------------------------------------------------------- prices


def load_prices_csv(path: str | Path) -> pd.DataFrame:
    """Read a long-format price CSV and check it is sane."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = set(PRICE_CSV_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return _validate_prices(df.rename(columns={"date": "ts"}).assign(source=f"csv:{Path(path).name}"))


def fetch_yfinance(symbols: Sequence[str], start: date, end: date | None = None) -> pd.DataFrame:
    """Download daily OHLCV bars through yfinance (optional dependency, needs network)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise RuntimeError('yfinance not installed: pip install -e ".[market]"') from exc

    raw = yf.download(
        list(symbols), start=start, end=end, auto_adjust=False,
        group_by="ticker", progress=False, threads=True,
    )
    frames: list[pd.DataFrame] = []
    available = set(raw.columns.get_level_values(0))
    for sym in symbols:
        if sym not in available:
            log.warning("no data returned for %s", sym)
            continue
        sub = raw[sym].dropna(how="all").reset_index()
        sub.columns = [str(c).strip().lower().replace(" ", "_") for c in sub.columns]
        frames.append(sub.rename(columns={"date": "ts"}).assign(symbol=sym))
    if not frames:
        raise RuntimeError("yfinance returned no data")
    return _validate_prices(pd.concat(frames, ignore_index=True).assign(source="yfinance"))


def _validate_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["ts"] = db.to_utc_naive(df["ts"]).values
    df = df.dropna(subset=["adj_close"])
    if (df["adj_close"] <= 0).any():
        raise ValueError("non-positive adj_close found")
    dupes = df.duplicated(subset=["symbol", "ts"])
    if dupes.any():
        raise ValueError(f"{int(dupes.sum())} duplicate (symbol, ts) rows")
    df["volume"] = df["volume"].fillna(0).astype("int64")
    return df.sort_values(["symbol", "ts"]).reset_index(drop=True)


def ingest_prices(con, df: pd.DataFrame) -> int:
    n = db.upsert_prices(con, df)
    log.info("upserted %d price rows for %d symbols", n, df["symbol"].nunique())
    return n


# --------------------------------------------------------------------------- news


def load_news_json(path: str | Path) -> list[NewsEvent]:
    payload = json.loads(Path(path).read_text())
    return [NewsEvent.model_validate(item) for item in payload]


def ingest_news(con, events: Sequence[NewsEvent]) -> int:
    """Store news events; returns how many were new. Articles seen before keep their ingested_at."""
    if not events:
        return 0
    now = db.utcnow()
    rows = [
        {
            "article_id": e.resolved_id(),
            "source": e.source,
            "url": e.url,
            "title": e.title,
            "body": e.body,
            "symbols": e.symbols,
            "published_at": e.published_at,
            "ingested_at": e.ingested_at or now,
        }
        for e in events
    ]
    return db.insert_news(con, pd.DataFrame(rows))


# --------------------------------------------------------------------------- CLI


def download_symbols(settings) -> tuple[str, ...]:
    """The model universe plus any cash symbols (e.g. BIL), which are stored but never fed to the models."""
    return settings.universe + tuple(s for s in settings.cash_symbols if s not in settings.universe)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=settings.db_path)
    parser = argparse.ArgumentParser(prog="regime-ingest", description="Load prices/news into DuckDB.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prices = sub.add_parser("prices", parents=[common])
    src = p_prices.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path)
    src.add_argument("--yfinance", action="store_true")
    p_prices.add_argument("--start", type=date.fromisoformat, default=settings.data_start)
    p_prices.add_argument("--end", type=date.fromisoformat, default=None)
    p_news = sub.add_parser("news", parents=[common])
    p_news.add_argument("--json", type=Path, required=True)
    args = parser.parse_args(argv)

    con = db.connect(args.db)
    try:
        if args.cmd == "prices":
            df = (
                load_prices_csv(args.csv) if args.csv
                else fetch_yfinance(download_symbols(settings), args.start, args.end)
            )
            ingest_prices(con, df)
        else:
            n = ingest_news(con, load_news_json(args.json))
            log.info("inserted %d new articles", n)
    finally:
        con.close()
    if args.cmd == "prices" and settings.notify:
        notify_after_ingest(args.db, settings.universe)
    if args.cmd == "prices" and os.environ.get("REGIME_POST_INGEST", "").strip() == "1":
        run_post_ingest_hooks(args.db)


POST_INGEST_GROUP = "regime_net.post_ingest"   # installed packages may register a hook(db_path) here


def run_post_ingest_hooks(db_path: Path) -> int:
    """REGIME_POST_INGEST=1: call each registered ``hook(db_path)``. A failing hook never fails the ingest.

    Returns the number of hooks that ran without error.
    """
    ok = 0
    for ep in importlib.metadata.entry_points(group=POST_INGEST_GROUP):
        try:
            ep.load()(str(db_path))
            ok += 1
        except Exception as e:  # noqa: BLE001
            log.warning("post-ingest hook %s failed: %s", ep.name, e)
    return ok


def notify_after_ingest(db_path: Path, universe: Sequence[str]) -> None:
    """REGIME_NOTIFY=1 hook: Mac notification for newly-on warning models. Never fails the ingest."""
    try:
        from regime_net import notify

        notify.run_safely(db_path, universe)
    except Exception as e:  # noqa: BLE001
        log.warning("notify skipped: %s", e)


if __name__ == "__main__":
    main()
