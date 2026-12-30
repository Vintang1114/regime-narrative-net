"""Data checks for the ``prices`` table. Read-only: nothing here changes the database.

Run after ``make data``::

    python -m regime_net.checks

Errors (duplicates, bad prices, universe symbols with no rows) make the command exit 1.
Warnings are printed but exit 0: very large one-day moves (could be real crashes), and gaps or
stale symbols (weekday counting cannot tell holidays and market closures from missing data).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

from regime_net import db
from regime_net.config import Settings

ERROR = "error"
WARNING = "warning"

MAX_ABS_LOG_RETURN = 0.25  # one-day |log return| above this is flagged (warning)
MAX_GAP_BDAYS = 5          # business days missing between two bars of one symbol
MAX_LAG_BDAYS = 3          # business days a symbol's last bar may trail the newest symbol
MAX_PRINTED = 30


@dataclass(frozen=True)
class Issue:
    severity: str  # ERROR or WARNING
    symbol: str | None
    date: date | None
    message: str


def _bdays_between(start: date, end: date) -> int:
    """Business days strictly between ``start`` and ``end`` (weekends skipped, holidays not)."""
    return int(np.busday_count(start + timedelta(days=1), end))


def check_prices(con: duckdb.DuckDBPyConnection, universe: Sequence[str] | None = None) -> list[Issue]:
    """Return every problem found in ``prices``.

    ``universe`` lists symbols that must have rows; by default, the configured universe.
    """
    if universe is None:
        universe = Settings.from_env().universe
    issues: list[Issue] = []

    for symbol, ts, n in con.execute(
        "SELECT symbol, ts, count(*) FROM prices GROUP BY symbol, ts HAVING count(*) > 1 ORDER BY symbol, ts"
    ).fetchall():
        issues.append(Issue(ERROR, symbol, ts.date(), f"{n} rows for the same symbol and date"))

    # DuckDB sorts NaN above every number, so ``adj_close > 0`` alone would let NaN through.
    for symbol, ts, value in con.execute(
        "SELECT symbol, ts, adj_close FROM prices "
        "WHERE adj_close IS NULL OR isnan(adj_close) OR adj_close <= 0 ORDER BY symbol, ts"
    ).fetchall():
        issues.append(Issue(ERROR, symbol, ts.date(), f"adjusted close is {value}, not a positive number"))

    for symbol, ts, ret in con.execute(
        f"""
        SELECT symbol, ts, r FROM (
            SELECT symbol, ts, ln(adj_close / lag(adj_close) OVER (PARTITION BY symbol ORDER BY ts)) AS r
            FROM prices WHERE adj_close > 0 AND NOT isnan(adj_close)
        ) WHERE abs(r) > {MAX_ABS_LOG_RETURN} ORDER BY symbol, ts
        """
    ).fetchall():
        issues.append(Issue(
            WARNING, symbol, ts.date(),
            f"one-day move of {np.expm1(ret):+.0%} (could be a real crash, or a bad price)",
        ))

    for symbol, prev_ts, ts in con.execute(
        """
        SELECT symbol, prev_ts, ts FROM (
            SELECT symbol, ts, lag(ts) OVER (PARTITION BY symbol ORDER BY ts) AS prev_ts FROM prices
        ) WHERE prev_ts IS NOT NULL AND ts > prev_ts + INTERVAL 7 DAY ORDER BY symbol, ts
        """
    ).fetchall():
        missing = _bdays_between(prev_ts.date(), ts.date())
        if missing > MAX_GAP_BDAYS:
            issues.append(Issue(
                WARNING, symbol, ts.date(),
                f"{missing} business days missing since {prev_ts.date()}",
            ))

    newest = db.fetch_one(con, "SELECT max(ts) FROM prices")[0]
    last_dates = con.execute("SELECT symbol, max(ts) FROM prices GROUP BY symbol ORDER BY symbol").fetchall()
    if newest is not None:
        for symbol, last in last_dates:
            behind = int(np.busday_count(last.date() + timedelta(days=1), newest.date() + timedelta(days=1)))
            if behind > MAX_LAG_BDAYS:
                issues.append(Issue(
                    WARNING, symbol, last.date(),
                    f"last price is {behind} business days behind the newest ({newest.date()})",
                ))

    present = {symbol for symbol, _ in last_dates}
    for symbol in universe:
        if symbol not in present:
            issues.append(Issue(ERROR, symbol, None, "in the universe but has no prices at all"))

    return issues


def summarize(con: duckdb.DuckDBPyConnection, issues: Sequence[Issue]) -> str:
    n_rows, n_symbols = db.fetch_one(con, "SELECT count(*), count(DISTINCT symbol) FROM prices")
    n_err = sum(i.severity == ERROR for i in issues)
    n_warn = len(issues) - n_err
    lines = [f"Checked {n_rows:,} price rows for {n_symbols} symbols: {n_err} errors, {n_warn} warnings."]
    if not issues:
        lines.append("All good: no duplicates, bad prices, gaps or stale symbols.")
    for issue in list(issues)[:MAX_PRINTED]:
        where = " ".join(str(x) for x in (issue.symbol, issue.date) if x is not None)
        lines.append(f"  {issue.severity.upper():7} {where}: {issue.message}")
    if len(issues) > MAX_PRINTED:
        lines.append(f"  ... and {len(issues) - MAX_PRINTED} more")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-check-data", description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args(argv)
    if not args.db.exists():
        print(f"No database at {args.db}. Run `make data` first.")
        return 1
    con = db.connect(args.db, read_only=True)
    try:
        issues = check_prices(con, settings.universe)
        print(summarize(con, issues))
    finally:
        con.close()
    return 1 if any(i.severity == ERROR for i in issues) else 0


if __name__ == "__main__":
    sys.exit(main())
