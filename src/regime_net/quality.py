"""Data-quality guard run after ``regime-ingest prices``.

Each newly ingested day is checked; a failing (date, symbol, reason) goes into ``suspect_days``.
When the latest day in ``prices`` is suspect, ingest skips the notify and post-ingest hooks, so one
bad print cannot flip an alert and fire a notification. The ingest itself still succeeds.

Rules, per new day and universe symbol:

* ``checks.py`` errors dated that day (duplicates, non-positive or missing adjusted close);
* |log return| above ``SIGMA_LIMIT`` times the standard deviation of the previous ``SIGMA_WINDOW``
  daily log returns (only once that many returns exist);
* zero or missing volume;
* the reference symbol's close unchanged from its previous bar (a stale print);
* no bar at all for that symbol on that day. Days before a symbol's first stored bar (before it began
  trading, e.g. HYG before 2007 in a run from 2005) are not checked: absence there is not missing data.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from regime_net import checks, db

log = logging.getLogger(__name__)

SIGMA_LIMIT = 5.0
SIGMA_WINDOW = 60
STALE_SYMBOL = "SPY"

MISSING = "missing bar"
ZERO_VOLUME = "zero or missing volume"
STALE_CLOSE = "close unchanged from prior day"


@dataclass(frozen=True)
class Suspect:
    date: date
    symbol: str
    reason: str


def existing_dates(con: duckdb.DuckDBPyConnection) -> set[date]:
    """Distinct bar dates already in ``prices`` (call before an upsert to learn which days are new)."""
    return {ts.date() for (ts,) in con.execute("SELECT DISTINCT ts FROM prices").fetchall()}


def check_days(
    con: duckdb.DuckDBPyConnection, days: Iterable[date], universe: Sequence[str],
    stale_symbol: str = STALE_SYMBOL,
) -> list[Suspect]:
    """Every rule failure on ``days`` for the ``universe`` symbols. Read-only."""
    days = sorted(set(days))
    if not days or not universe:
        return []
    wanted = set(days)
    out: list[Suspect] = []

    for issue in checks.check_prices(con, universe):
        if issue.severity == checks.ERROR and issue.date in wanted and issue.symbol is not None:
            out.append(Suspect(issue.date, issue.symbol, issue.message))

    placeholders = ", ".join("?" for _ in universe)
    bars = con.execute(
        f"SELECT symbol, ts, close, adj_close, volume FROM prices WHERE symbol IN ({placeholders}) "
        "ORDER BY symbol, ts",
        list(universe),
    ).df()
    by_symbol = {s: g.set_index(g["ts"].dt.date) for s, g in bars.groupby("symbol")}

    for symbol in universe:
        g = by_symbol.get(symbol)
        if g is None:
            out.extend(Suspect(d, symbol, MISSING) for d in days)
            continue
        adj = g["adj_close"].where(g["adj_close"] > 0)
        ret = np.log(adj / adj.shift(1))
        sigma = ret.rolling(SIGMA_WINDOW, min_periods=SIGMA_WINDOW).std().shift(1)
        close = g["close"].fillna(g["adj_close"])
        prev_close = close.shift(1)
        first_bar = g.index.min()
        for d in days:
            if d < first_bar:     # before inception: nothing to check
                continue
            if d not in g.index:
                out.append(Suspect(d, symbol, MISSING))
                continue
            vol = g.at[d, "volume"]
            if pd.isna(vol) or vol <= 0:
                out.append(Suspect(d, symbol, ZERO_VOLUME))
            r, s = ret.get(d), sigma.get(d)
            if pd.notna(r) and pd.notna(s) and abs(r) > SIGMA_LIMIT * s:
                out.append(Suspect(d, symbol, f"move of {r / s:+.1f} sigma (trailing {SIGMA_WINDOW}-day)"))
            if symbol == stale_symbol and pd.notna(prev_close.get(d)) and close.get(d) == prev_close.get(d):
                out.append(Suspect(d, symbol, STALE_CLOSE))
    return sorted(set(out), key=lambda x: (x.date, x.symbol, x.reason))


def record(con: duckdb.DuckDBPyConnection, days: Iterable[date], suspects: Sequence[Suspect]) -> None:
    """Replace the ``suspect_days`` rows for ``days`` with ``suspects`` (a re-checked day can clear)."""
    days = sorted(set(days))
    if days:
        con.executemany("DELETE FROM suspect_days WHERE date = ?", [[d] for d in days])
    if suspects:
        con.executemany(
            "INSERT OR REPLACE INTO suspect_days VALUES (?, ?, ?)",
            [[s.date, s.symbol, s.reason] for s in suspects],
        )


def latest_day_reasons(con: duckdb.DuckDBPyConnection) -> list[str]:
    """``"SYMBOL: reason"`` for each suspect row on the latest date in ``prices``; empty when clean."""
    row = db.fetch_one(con, "SELECT max(ts) FROM prices")
    if not row or row[0] is None:
        return []
    rows = con.execute(
        "SELECT symbol, reason FROM suspect_days WHERE date = ? ORDER BY symbol, reason", [row[0].date()]
    ).fetchall()
    return [f"{symbol}: {reason}" for symbol, reason in rows]


def latest_day_suspect(db_path: str | Path) -> list[str]:
    """For the dashboard: why the latest price day is suspect, or ``[]`` when it is not (or no DB)."""
    if not Path(db_path).exists():
        return []
    try:
        con = db.connect(db_path, read_only=True)
    except duckdb.Error as e:
        log.warning("suspect check skipped: %s", e)
        return []
    try:
        return latest_day_reasons(con)
    except duckdb.CatalogException:   # a database made before suspect_days existed
        return []
    finally:
        con.close()


def guard(
    con: duckdb.DuckDBPyConnection, new_days: Iterable[date], universe: Sequence[str]
) -> list[str]:
    """Check and record ``new_days``; return the latest day's suspect reasons (empty means hooks may run)."""
    new_days = set(new_days)
    suspects = check_days(con, new_days, universe)
    record(con, new_days, suspects)
    if suspects:
        log.warning("%d suspect rows on %d new days", len(suspects), len({s.date for s in suspects}))
    return latest_day_reasons(con)
