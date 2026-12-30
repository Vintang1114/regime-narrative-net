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
import logging
import os
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from regime_net import db, quality
from regime_net.config import DEFAULT_DATA_START, Settings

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


MARKET_TZ = ZoneInfo("America/New_York")
CLOSE_HOUR = 17   # a bar dated today in New York counts as a close only from 17:00 New York time


def _now_new_york() -> datetime:
    return datetime.now(MARKET_TZ)


def drop_unfinished_bars(df: pd.DataFrame, clock: Callable[[], datetime] = _now_new_york) -> pd.DataFrame:
    """Drop rows dated today in New York before 17:00 there, so an intraday bar is never stored as a close.

    ``clock`` returns the current time (tz-aware; naive is read as New York time).
    """
    now = clock()
    now = now.replace(tzinfo=MARKET_TZ) if now.tzinfo is None else now.astimezone(MARKET_TZ)
    if now.hour >= CLOSE_HOUR or df.empty:
        return df
    today = now.date()
    is_today = pd.to_datetime(df["ts"]).dt.date == today
    if is_today.any():
        log.warning("dropped %d price rows dated %s (%s): New York time is %s, before %d:00",
                    int(is_today.sum()), today, ", ".join(sorted(df.loc[is_today, "symbol"].astype(str))),
                    now.strftime("%H:%M"), CLOSE_HOUR)
    return df.loc[~is_today].reset_index(drop=True)


def ingest_prices(con, df: pd.DataFrame, clock: Callable[[], datetime] = _now_new_york) -> int:
    df = drop_unfinished_bars(df, clock)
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
    suspect: list[str] = []
    try:
        if args.cmd == "prices":
            df = (
                load_prices_csv(args.csv) if args.csv
                else fetch_yfinance(download_symbols(settings), args.start, args.end)
            )
            before = quality.existing_dates(con)
            ingest_prices(con, df)
            suspect = guard_after_ingest(con, quality.existing_dates(con) - before, settings.universe)
        else:
            n = ingest_news(con, load_news_json(args.json))
            log.info("inserted %d new articles", n)
    finally:
        con.close()
    if args.cmd != "prices":
        return
    if settings.backup:  # first, and also for suspect days: the history cannot be rebuilt
        backup_after_ingest(args.db, settings.backup_dir)
    if suspect:
        log.warning("latest price day is suspect, skipping notify and post-ingest hooks: %s",
                    "; ".join(suspect))
        return
    if settings.notify:
        notify_after_ingest(args.db, settings.universe, settings.data_start)
    if post_ingest_on():
        run_post_ingest_hooks(args.db)


def guard_after_ingest(con, new_days, universe: Sequence[str]) -> list[str]:
    """Run the data-quality guard; returns the latest day's suspect reasons. Never fails the ingest.

    Fails closed: if the guard itself errors, the error is logged and returned as a reason, so the hooks
    are skipped.
    """
    try:
        return quality.guard(con, new_days, universe)
    except Exception as e:  # noqa: BLE001
        log.warning("data-quality guard failed: %s", e)
        return [f"data-quality guard failed: {e}"]


POST_INGEST_GROUP = "regime_net.post_ingest"   # installed packages may register a hook(db_path) here


def post_ingest_on() -> bool:
    """REGIME_POST_INGEST=1 in the environment (``.env`` is loaded by ``Settings.from_env()``)."""
    return os.environ.get("REGIME_POST_INGEST", "").strip() == "1"


def post_ingest_hooks_installed() -> bool:
    """At least one hook is registered in :data:`POST_INGEST_GROUP`. Nothing is loaded."""
    return any(True for _ in importlib.metadata.entry_points(group=POST_INGEST_GROUP))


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


def backup_after_ingest(db_path: Path, second_dir: Path | None = None) -> None:
    """Copy the database to today's backup (REGIME_BACKUP=0 turns it off). Never fails the ingest."""
    try:
        from regime_net import backup

        log.info("database backed up to %s", backup.backup(db_path, None, backup.KEEP, second_dir))
    except Exception as e:  # noqa: BLE001
        log.warning("database backup failed: %s", e)


def notify_after_ingest(db_path: Path, universe: Sequence[str],
                        data_start: date = DEFAULT_DATA_START) -> None:
    """REGIME_NOTIFY=1 hook: Mac notification for newly-on warning models. Never fails the ingest."""
    try:
        from regime_net import notify

        notify.run_safely(db_path, universe, data_start)
    except Exception as e:  # noqa: BLE001
        log.warning("notify skipped: %s", e)


if __name__ == "__main__":
    main()
