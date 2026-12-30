"""Tests for the read-only prices checker, on small synthetic DuckDB files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_net import checks, db

UNIVERSE = ("SPY", "TLT")


def _bars(symbol: str, dates: pd.DatetimeIndex, prices: np.ndarray | None = None) -> pd.DataFrame:
    if prices is None:
        prices = 100 * np.exp(np.cumsum(np.full(len(dates), 0.001)))
    return pd.DataFrame({
        "symbol": symbol, "ts": dates, "open": prices, "high": prices, "low": prices,
        "close": prices, "adj_close": prices, "volume": 1000, "source": "test",
    })


def _make_db(tmp_path: Path, *frames: pd.DataFrame) -> Path:
    path = tmp_path / "prices.duckdb"
    con = db.connect(path)
    for frame in frames:
        db.upsert_prices(con, frame)
    con.close()
    return path


def _clean_frames() -> list[pd.DataFrame]:
    dates = pd.bdate_range("2024-01-02", periods=60)
    return [_bars(s, dates) for s in UNIVERSE]


def _issues(path: Path) -> list[checks.Issue]:
    con = db.connect(path, read_only=True)
    try:
        return checks.check_prices(con, UNIVERSE)
    finally:
        con.close()


def _only(issues: list[checks.Issue], severity: str, symbol: str) -> checks.Issue:
    assert len(issues) == 1, issues
    assert (issues[0].severity, issues[0].symbol) == (severity, symbol)
    return issues[0]


def test_clean_data_has_no_issues(tmp_path):
    assert _issues(_make_db(tmp_path, *_clean_frames())) == []


def test_duplicate_rows_are_errors(tmp_path):
    path = tmp_path / "dup.duckdb"
    frames = _clean_frames()
    con = db.connect(path)
    for frame in frames:
        db.upsert_prices(con, frame)
    # The real table's primary key blocks duplicates, so copy the rows into a table without one.
    con.execute("CREATE TABLE p2 AS SELECT * FROM prices")
    con.execute("DROP TABLE prices")
    con.execute("ALTER TABLE p2 RENAME TO prices")
    con.execute("INSERT INTO prices SELECT * FROM prices WHERE symbol = 'SPY' AND ts = ?",
                [frames[0]["ts"].iloc[10]])
    con.close()
    issue = _only(_issues(path), checks.ERROR, "SPY")
    assert issue.date == frames[0]["ts"].iloc[10].date()
    assert "2 rows" in issue.message


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan")])
def test_non_positive_or_nan_adj_close_is_error(tmp_path, bad):
    spy, tlt = _clean_frames()
    path = _make_db(tmp_path, spy, tlt)
    con = db.connect(path)  # set in SQL: pandas would turn NaN into NULL on the way in
    con.execute("UPDATE prices SET adj_close = ? WHERE symbol = 'SPY' AND ts = ?", [bad, spy["ts"].iloc[59]])
    con.close()  # last bar, so no return or gap is affected
    issue = _only(_issues(path), checks.ERROR, "SPY")
    assert issue.date == spy["ts"].iloc[59].date()


def test_big_one_day_move_is_only_a_warning(tmp_path):
    spy, tlt = _clean_frames()
    spy.loc[30:, "adj_close"] *= 0.7  # a -30% day
    issues = _issues(_make_db(tmp_path, spy, tlt))
    issue = _only(issues, checks.WARNING, "SPY")
    assert issue.date == spy["ts"].iloc[30].date()
    assert "-30%" in issue.message


def test_gap_of_more_than_five_business_days_is_warning(tmp_path):
    spy, tlt = _clean_frames()
    spy = spy.drop(index=range(20, 26))  # six business days missing
    issue = _only(_issues(_make_db(tmp_path, spy, tlt)), checks.WARNING, "SPY")
    assert issue.date == spy.loc[26, "ts"].date()
    assert "6 business days" in issue.message


def test_five_missing_business_days_is_fine(tmp_path):
    spy, tlt = _clean_frames()
    assert _issues(_make_db(tmp_path, spy.drop(index=range(20, 25)), tlt)) == []


def test_stale_symbol_is_warning(tmp_path):
    spy, tlt = _clean_frames()
    issue = _only(_issues(_make_db(tmp_path, spy, tlt.iloc[:-4])), checks.WARNING, "TLT")
    assert "4 business days behind" in issue.message
    assert _issues(_make_db(tmp_path, spy, tlt.iloc[:-3])) == []


def test_universe_symbol_with_no_rows_is_error(tmp_path):
    spy, _ = _clean_frames()
    issue = _only(_issues(_make_db(tmp_path, spy)), checks.ERROR, "TLT")
    assert issue.date is None


def test_checks_do_not_change_the_data(tmp_path):
    spy, tlt = _clean_frames()
    spy.loc[59, "adj_close"] = -1.0
    path = _make_db(tmp_path, spy, tlt)
    before = path.read_bytes()
    _issues(path)
    assert path.read_bytes() == before


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REGIME_UNIVERSE", ",".join(UNIVERSE))
    spy, tlt = _clean_frames()

    clean = _make_db(tmp_path / "clean", spy, tlt)
    assert checks.main(["--db", str(clean)]) == 0
    assert "0 errors, 0 warnings" in capsys.readouterr().out

    crash = spy.copy()
    crash.loc[30:, "adj_close"] *= 0.7
    warn_only = _make_db(tmp_path / "warn", crash, tlt)
    assert checks.main(["--db", str(warn_only)]) == 0
    assert "0 errors, 1 warnings" in capsys.readouterr().out

    gap_and_stale = _make_db(tmp_path / "gap", spy.drop(index=range(20, 26)), tlt.iloc[:-4])
    assert checks.main(["--db", str(gap_and_stale)]) == 0
    assert "0 errors, 2 warnings" in capsys.readouterr().out

    missing = _make_db(tmp_path / "missing", spy)
    assert checks.main(["--db", str(missing)]) == 1
    assert "TLT" in capsys.readouterr().out

    assert checks.main(["--db", str(tmp_path / "nope.duckdb")]) == 1
