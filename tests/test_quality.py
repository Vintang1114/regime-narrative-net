"""Data-quality guard after price ingest (item 38) and the intraday-bar drop (item 47). Offline, synthetic."""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_net import db, ingest, notify, quality

UNIVERSE = ("SPY", "TLT")
N_DAYS = 80


def _bars(symbol: str, n: int = N_DAYS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    return pd.DataFrame({
        "symbol": symbol, "ts": dates, "open": prices, "high": prices, "low": prices,
        "close": prices, "adj_close": prices, "volume": 1000, "source": "test",
    })


def _frames() -> dict[str, pd.DataFrame]:
    return {s: _bars(s, seed=i) for i, s in enumerate(UNIVERSE)}


def _con(frames: dict[str, pd.DataFrame]):
    con = db.connect(":memory:")
    for f in frames.values():
        db.upsert_prices(con, f)
    return con


def _last_day(frames) -> date:
    return frames["SPY"]["ts"].iloc[-1].date()


def _check_last(frames) -> list[quality.Suspect]:
    con = _con(frames)
    try:
        return quality.check_days(con, [_last_day(frames)], UNIVERSE)
    finally:
        con.close()


def test_clean_day_has_no_suspects():
    assert _check_last(_frames()) == []


def test_five_sigma_move_is_suspect():
    frames = _frames()
    f = frames["TLT"]
    f.loc[f.index[-1], ["close", "adj_close"]] = f["adj_close"].iloc[-2] * 1.3
    (s,) = _check_last(frames)
    assert (s.symbol, s.date) == ("TLT", _last_day(frames)) and "sigma" in s.reason


def test_moderate_move_is_not_suspect():
    frames = _frames()
    f = frames["TLT"]
    f.loc[f.index[-1], ["close", "adj_close"]] = f["adj_close"].iloc[-2] * 1.02
    assert _check_last(frames) == []


def test_sigma_rule_needs_a_full_window():
    frames = {s: f.iloc[:30].copy() for s, f in _frames().items()}
    f = frames["TLT"]
    f.loc[f.index[-1], ["close", "adj_close"]] = f["adj_close"].iloc[-2] * 1.3
    assert _check_last(frames) == []


def test_zero_volume_is_suspect():
    frames = _frames()
    frames["TLT"].loc[frames["TLT"].index[-1], "volume"] = 0
    assert [(s.symbol, s.reason) for s in _check_last(frames)] == [("TLT", quality.ZERO_VOLUME)]


def test_missing_volume_is_suspect():
    frames = _frames()
    frames["SPY"]["volume"] = frames["SPY"]["volume"].astype("float")
    frames["SPY"].loc[frames["SPY"].index[-1], "volume"] = np.nan
    assert [(s.symbol, s.reason) for s in _check_last(frames)] == [("SPY", quality.ZERO_VOLUME)]


def test_unchanged_spy_close_is_suspect():
    frames = _frames()
    f = frames["SPY"]
    f.loc[f.index[-1], ["close", "adj_close"]] = f["close"].iloc[-2]
    assert [(s.symbol, s.reason) for s in _check_last(frames)] == [("SPY", quality.STALE_CLOSE)]


def test_unchanged_close_only_checked_for_spy():
    frames = _frames()
    f = frames["TLT"]
    f.loc[f.index[-1], ["close", "adj_close"]] = f["close"].iloc[-2]
    assert _check_last(frames) == []


def test_missing_symbol_on_a_day_is_suspect():
    frames = _frames()
    frames["TLT"] = frames["TLT"].iloc[:-1]
    assert [(s.symbol, s.reason) for s in _check_last(frames)] == [("TLT", quality.MISSING)]


def test_symbol_absent_everywhere_is_suspect():
    con = _con({"SPY": _bars("SPY")})
    try:
        day = _bars("SPY")["ts"].iloc[-1].date()
        got = quality.check_days(con, [day], ("SPY", "GLD"))
    finally:
        con.close()
    assert [(s.symbol, s.reason) for s in got] == [("GLD", quality.MISSING)]


def test_record_replaces_rows_for_rechecked_days():
    con = _con(_frames())
    day = date(2024, 4, 19)
    quality.record(con, [day], [quality.Suspect(day, "SPY", quality.STALE_CLOSE)])
    assert db.fetch_one(con, "SELECT count(*) FROM suspect_days")[0] == 1
    quality.record(con, [day], [])
    assert db.fetch_one(con, "SELECT count(*) FROM suspect_days")[0] == 0
    con.close()


def test_latest_day_suspect_reads_the_db(tmp_path):
    path = tmp_path / "r.duckdb"
    assert quality.latest_day_suspect(path) == []
    frames = _frames()
    frames["TLT"].loc[frames["TLT"].index[-1], "volume"] = 0
    con = db.connect(path)
    for f in frames.values():
        db.upsert_prices(con, f)
    quality.guard(con, quality.existing_dates(con), UNIVERSE)
    con.close()
    assert quality.latest_day_suspect(path) == [f"TLT: {quality.ZERO_VOLUME}"]


def test_latest_day_suspect_on_db_without_the_table(tmp_path):
    import duckdb

    path = tmp_path / "old.duckdb"
    duckdb.connect(str(path)).close()
    assert quality.latest_day_suspect(path) == []


# --------------------------------------------------------------------------- ingest wiring


def _csv(tmp_path: Path, frames: dict[str, pd.DataFrame], name: str = "p.csv") -> Path:
    long = pd.concat(frames.values()).drop(columns="source").rename(columns={"ts": "date"})
    path = tmp_path / name
    long.to_csv(path, index=False)
    return path


@pytest.fixture
def hooks(monkeypatch):
    monkeypatch.setenv("REGIME_NOTIFY", "1")
    monkeypatch.setenv("REGIME_POST_INGEST", "1")
    monkeypatch.setenv("REGIME_UNIVERSE", ",".join(UNIVERSE))
    monkeypatch.setattr("dotenv.load_dotenv", lambda **_k: False)
    calls = []
    monkeypatch.setattr(notify, "run_safely", lambda *a, **k: calls.append("notify"))
    monkeypatch.setattr(ingest, "run_post_ingest_hooks", lambda *a, **k: calls.append("post"))
    return calls


def test_clean_ingest_runs_hooks(tmp_path, hooks):
    ingest.main(["prices", "--csv", str(_csv(tmp_path, _frames())), "--db", str(tmp_path / "r.duckdb")])
    assert hooks == ["notify", "post"]
    assert quality.latest_day_suspect(tmp_path / "r.duckdb") == []


def test_suspect_latest_day_skips_hooks_but_ingest_succeeds(tmp_path, hooks, caplog):
    path = tmp_path / "r.duckdb"
    frames = _frames()
    full = {s: f.copy() for s, f in frames.items()}
    ingest.main(["prices", "--csv", str(_csv(tmp_path, {s: f.iloc[:-1] for s, f in frames.items()})),
                 "--db", str(path)])
    hooks.clear()
    full["SPY"].loc[full["SPY"].index[-1], "volume"] = 0
    with caplog.at_level(logging.WARNING):
        ingest.main(["prices", "--csv", str(_csv(tmp_path, full, "p2.csv")), "--db", str(path)])
    assert hooks == []
    assert "skipping notify and post-ingest hooks" in caplog.text
    assert quality.latest_day_suspect(path) == [f"SPY: {quality.ZERO_VOLUME}"]
    con = db.connect(path, read_only=True)
    assert db.fetch_one(con, "SELECT count(*) FROM prices")[0] == 2 * N_DAYS
    rows = con.execute("SELECT date, symbol FROM suspect_days").fetchall()
    con.close()
    assert rows == [(_last_day(full), "SPY")]   # only the newly ingested day was checked


def test_guard_error_fails_closed_but_ingest_succeeds(tmp_path, hooks, monkeypatch, caplog):
    def boom(*_a, **_k):
        raise RuntimeError("guard broke")

    monkeypatch.setattr(quality, "guard", boom)
    path = tmp_path / "r.duckdb"
    with caplog.at_level(logging.WARNING):
        ingest.main(["prices", "--csv", str(_csv(tmp_path, _frames())), "--db", str(path)])
    assert hooks == []
    assert "guard broke" in caplog.text and "skipping notify and post-ingest hooks" in caplog.text
    con = db.connect(path, read_only=True)
    assert db.fetch_one(con, "SELECT count(*) FROM prices")[0] == 2 * N_DAYS
    con.close()


# --------------------------------------------------------------------------- item 47: intraday bars

NY = ingest.MARKET_TZ


def _today_frame(today: date) -> pd.DataFrame:
    return pd.DataFrame({"symbol": ["SPY", "SPY", "TLT"],
                         "ts": pd.to_datetime([date(2024, 6, 3), today, today]),
                         "adj_close": [1.0, 2.0, 3.0]})


def test_bar_dated_today_is_dropped_before_17_new_york(caplog):
    today = date(2024, 6, 4)
    with caplog.at_level(logging.WARNING):
        out = ingest.drop_unfinished_bars(_today_frame(today),
                                          lambda: datetime(2024, 6, 4, 16, 59, tzinfo=NY))
    assert list(out["ts"].dt.date) == [date(2024, 6, 3)]
    assert "dropped 2 price rows dated 2024-06-04" in caplog.text


def test_bar_dated_today_is_kept_from_17_new_york():
    today = date(2024, 6, 4)
    out = ingest.drop_unfinished_bars(_today_frame(today), lambda: datetime(2024, 6, 4, 17, 0, tzinfo=NY))
    assert len(out) == 3


def test_past_dates_are_always_kept():
    out = ingest.drop_unfinished_bars(_today_frame(date(2024, 6, 3)),
                                      lambda: datetime(2024, 6, 4, 9, 30, tzinfo=NY))
    assert len(out) == 3


def test_clock_in_another_zone_is_read_in_new_york():
    # 20:00 UTC on 4 June is 16:00 in New York (EDT): still before the close.
    from zoneinfo import ZoneInfo

    out = ingest.drop_unfinished_bars(_today_frame(date(2024, 6, 4)),
                                      lambda: datetime(2024, 6, 4, 20, 0, tzinfo=ZoneInfo("UTC")))
    assert len(out) == 1


def test_ingest_prices_uses_the_clock(con):
    df = _bars("SPY", n=3)
    last = df["ts"].iloc[-1].date()
    clock = lambda: datetime(last.year, last.month, last.day, 10, 0, tzinfo=NY)  # noqa: E731
    ingest.ingest_prices(con, df, clock)
    assert db.fetch_one(con, "SELECT count(*) FROM prices")[0] == 2
