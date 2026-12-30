"""Extended history from 2005 (item 53): staggered inception dates, no filling, the ``available``
universe rule and the unchanged default. Offline and synthetic."""

from __future__ import annotations

import json
import sys
import types
from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, extended, holdout, ingest, quality

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)
DROP = {"run_id", "universe_rule", "fold_universes", "episodes", "chance", "regimes"}


def _comparable(results):
    return {m: {k: v for k, v in r.items() if k not in DROP} for m, r in results.items()}


def _assert_same_results(a, b):
    assert list(a) == list(b)
    assert json.dumps(_comparable(a), default=str, sort_keys=True) == json.dumps(
        _comparable(b), default=str, sort_keys=True)
    first_a, first_b = next(iter(a.values())), next(iter(b.values()))
    pd.testing.assert_frame_equal(first_a["episodes"], first_b["episodes"])
    pd.testing.assert_frame_equal(first_a["chance"], first_b["chance"])


def _staggered(synthetic_returns, late_from: int = 250):
    """SPY/QQQ/TLT/GLD complete; HYG and UUP start at row ``late_from`` (NaN before, as before inception)."""
    base = synthetic_returns(n=800, crash_at=600)
    rng = np.random.default_rng(7)
    late = pd.DataFrame(rng.normal(0, 0.004, (len(base), 2)), index=base.index, columns=["HYG", "UUP"])
    late.iloc[:late_from] = np.nan
    return base, base.join(late)


# --------------------------------------------------------------------------- the unchanged default


@pytest.mark.parametrize("rule", extended.UNIVERSE_RULES)
def test_complete_data_gives_exactly_the_default_results(con, synthetic_returns, rule):
    rets = synthetic_returns(n=800, crash_at=600)
    default = evaluate.run_evaluation(con, rets, CFG)
    ext = extended.run_extended(con, rets, CFG, universe_rule=rule)
    _assert_same_results(default, ext)
    assert all(u == list(rets.columns) for u in ext["hankel_dmd_shift"]["fold_universes"])


def test_default_evaluation_is_untouched(con, synthetic_returns):
    """The default run is still the plain walk_forward run, logged under its own kind only."""
    rets = synthetic_returns(n=800, crash_at=600)
    a = evaluate.run_evaluation(con, rets, CFG)
    b = evaluate.run_evaluation(con, rets, CFG)
    _assert_same_results(a, b)
    kinds = con.execute("SELECT DISTINCT kind FROM runs").fetchall()
    assert kinds == [("walk_forward",)]
    config = json.loads(db.fetch_one(con, "SELECT config_json FROM runs LIMIT 1")[0])
    assert "universe_rule" not in config


def test_default_loader_still_drops_incomplete_days(con):
    _store(con, {"SPY": _prices(10), "HYG": _prices(10, start=4)})
    assert len(db.load_log_returns(con, ["SPY", "HYG"])) == 5        # only days both have, minus the first


# --------------------------------------------------------------------------- no filling


def _prices(n: int, start: int = 0, skip: tuple[int, ...] = (), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2005-01-03", periods=n)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    keep = [i for i in range(start, n) if i not in skip]
    return pd.DataFrame({"ts": days[keep], "open": px[keep], "high": px[keep], "low": px[keep],
                         "close": px[keep], "adj_close": px[keep], "volume": 1000, "source": "test"})


def _store(con, frames):
    for sym, f in frames.items():
        db.upsert_prices(con, f.assign(symbol=sym))


def test_load_returns_never_fills_before_inception_or_gaps(con):
    _store(con, {"SPY": _prices(10), "HYG": _prices(10, start=4, seed=1),
                 "TLT": _prices(10, skip=(6,), seed=2)})
    r = extended.load_returns(con, ["SPY", "HYG", "TLT"])
    assert len(r) == 9 and r["SPY"].notna().all()
    assert r["HYG"].iloc[:4].isna().all() and r["HYG"].iloc[4:].notna().all()   # first return on day 5
    assert r["TLT"].isna().sum() == 2                                            # the gap and the day after
    assert extended.first_return_dates(r)["HYG"] == pd.Timestamp("2005-01-10")


# --------------------------------------------------------------------------- the available rule


def test_available_universe_never_adds_a_late_symbol(synthetic_returns):
    _, rets = _staggered(synthetic_returns)
    assert extended.available_universe(rets, rets.index[-1]) == ("SPY", "QQQ", "TLT", "GLD")
    only = rets.loc[rets.index >= rets.index[250]]
    assert extended.available_universe(only, only.index[-1]) == tuple(rets.columns)


def test_staggered_run_equals_default_on_the_symbols_live_from_the_start(con, synthetic_returns):
    base, rets = _staggered(synthetic_returns)
    ext = extended.run_extended(con, rets, CFG)
    _assert_same_results(evaluate.run_evaluation(con, base, CFG), ext)
    for u in ext["dmd_recon_error"]["fold_universes"]:
        assert "HYG" not in u and "UUP" not in u


def test_vol_spike_is_unaffected_by_the_other_symbols(con, synthetic_returns):
    base, rets = _staggered(synthetic_returns)
    rets.iloc[400:405, rets.columns.get_loc("GLD")] = np.nan     # a gap in another symbol
    a = extended.run_extended(con, rets, CFG)
    b = extended.run_extended(con, base[["SPY", "QQQ"]], CFG)
    for m in ("vol_spike_20d", "vol_spike_persist3"):
        assert a[m]["folds"] == b[m]["folds"] and a[m]["auc"] == b[m]["auc"]


def test_a_gap_removes_the_symbol_only_from_folds_whose_window_holds_it(con, synthetic_returns):
    rets = synthetic_returns(n=800, crash_at=600)
    gap = 650
    rets.iloc[gap, rets.columns.get_loc("GLD")] = np.nan
    ext = extended.run_extended(con, rets, CFG)
    r = ext["hankel_dmd_shift"]
    for f, u in zip(r["folds"], r["fold_universes"], strict=True):
        assert ("GLD" in u) == (f["test_end"] < rets.index[gap])
    assert any("GLD" in u for u in r["fold_universes"]) and not all("GLD" in u for u in r["fold_universes"])

    # Folds before the gap score exactly as the complete four-symbol default does.
    default = evaluate.run_evaluation(con, synthetic_returns(n=800, crash_at=600), CFG)
    k = sum("GLD" in u for u in r["fold_universes"])
    assert r["folds"][:k] == default["hankel_dmd_shift"]["folds"][:k]


def test_fixed_rule_drops_days_before_inception(con, synthetic_returns):
    _, rets = _staggered(synthetic_returns)
    ext = extended.run_extended(con, rets, CFG, universe_rule="fixed")
    assert ext["vol_spike_20d"]["n_folds"] < extended.run_extended(con, rets, CFG)["vol_spike_20d"]["n_folds"]
    assert all(u == list(rets.columns) for u in ext["hankel_dmd_shift"]["fold_universes"])


def test_runs_are_logged_as_extended(con, synthetic_returns):
    _, rets = _staggered(synthetic_returns)
    extended.run_extended(con, rets, CFG)
    assert con.execute("SELECT DISTINCT kind, status FROM runs").fetchall() == [("extended", "ok")]
    sql = ("SELECT config_json FROM runs "
           "WHERE json_extract_string(config_json, '$.model') = 'hankel_dmd_shift'")
    config = json.loads(db.fetch_one(con, sql)[0])
    assert config["idea"] == extended.IDEA_ID and config["universe_rule"] == "available"
    assert config["first_return"]["HYG"] == rets.index[250].date().isoformat()


def test_refuses_holdout_days_and_unknown_rules(con, synthetic_returns):
    rets = synthetic_returns(n=800)
    with pytest.raises(ValueError, match="through"):
        extended.run_extended(con, rets, CFG, end=date(2026, 3, 1))
    with pytest.raises(ValueError, match="universe_rule"):
        extended.run_extended(con, rets, CFG, universe_rule="everything")


def test_summary_reports_onsets_and_verdict(con, synthetic_returns):
    _, rets = _staggered(synthetic_returns)
    table = extended.summary_table(extended.run_extended(con, rets, CFG))
    assert list(table.index) == list(evaluate.REPORTED)
    assert table.loc["vol_spike_20d", "auc_gain verdict"] == "-"
    assert table.loc["hankel_dmd_shift", "auc_gain verdict"] in {"success", "wrong direction", "inconclusive"}
    few = table["onsets"] < holdout.MIN_ONSETS
    assert (table.loc[few, "event claim"] == "inconclusive (<5 onsets)").all()


def test_extended_idea_is_declared_with_a_reading_rule():
    assert extended.IDEA_ID in holdout.logged_ideas()
    assert "auc_gain" in holdout.reading_rules()[extended.IDEA_ID]


# --------------------------------------------------------------------------- ingest from 2005


def _fake_yfinance(inception: dict[str, int], n: int = 120):
    days = pd.bdate_range("2005-01-03", periods=n, name="Date")
    frames = {}
    for i, sym in enumerate(inception):
        px = 50 * np.exp(np.cumsum(np.random.default_rng(i).normal(0, 0.01, n)))
        f = pd.DataFrame({"Open": px, "High": px, "Low": px, "Close": px, "Adj Close": px,
                          "Volume": 1000.0}, index=days)
        f.iloc[: inception[sym]] = np.nan          # yfinance pads a later listing with NaN rows
        frames[sym] = f
    raw = pd.concat(frames, axis=1)
    calls = []

    def download(symbols, start=None, end=None, **_k):
        calls.append(start)
        return raw.loc[raw.index >= pd.Timestamp(start)]

    return types.SimpleNamespace(download=download, calls=calls), days


def test_ingest_from_2005_keeps_absence_before_inception(tmp_path, monkeypatch):
    fake, days = _fake_yfinance({"SPY": 0, "HYG": 60, "BIL": 0})
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,HYG")
    path = tmp_path / "x.duckdb"
    ingest.main(["prices", "--yfinance", "--start", "2005-01-01", "--db", str(path)])
    assert fake.calls == [date(2005, 1, 1)]

    con = db.connect(path, read_only=True)
    try:
        rows = dict(con.execute("SELECT symbol, count(*) FROM prices GROUP BY symbol").fetchall())
        assert rows == {"SPY": 120, "HYG": 60, "BIL": 120}
        first_hyg = db.fetch_one(con, "SELECT min(ts) FROM prices WHERE symbol = 'HYG'")[0]
        assert first_hyg == days[60]
        assert db.fetch_one(con, "SELECT count(*) FROM prices WHERE adj_close IS NULL")[0] == 0
        sql = "SELECT count(*) FROM suspect_days WHERE reason = ?"
        assert db.fetch_one(con, sql, [quality.MISSING])[0] == 0
    finally:
        con.close()


def test_quality_still_flags_a_missing_bar_after_inception():
    con = db.connect(":memory:")
    try:
        _store(con, {"SPY": _prices(80), "HYG": _prices(80, start=30, skip=(50,), seed=1)})
        days = [d.date() for d in pd.bdate_range("2005-01-03", periods=80)]
        found = quality.check_days(con, days, ("SPY", "HYG", "UUP"))
        missing = [s for s in found if s.reason == quality.MISSING]
        hyg = {s.date for s in missing if s.symbol == "HYG"}
        assert hyg == {days[50]}                                         # not the 30 days before inception
        assert {s.date for s in missing if s.symbol == "UUP"} == set(days)   # no bars at all: still missing
    finally:
        con.close()


# --------------------------------------------------------------------------- CLI


def test_cli_runs_from_2005_and_logs_extended(tmp_path, monkeypatch, capsys, synthetic_returns):
    _, rets = _staggered(synthetic_returns)
    rets.index = pd.bdate_range("2005-01-04", periods=len(rets), name="ts")
    path = tmp_path / "x.duckdb"
    con = db.connect(path)
    for sym in rets.columns:
        px = 100 * np.exp(rets[sym].dropna().cumsum())
        db.upsert_prices(con, pd.DataFrame({"symbol": sym, "ts": px.index, "open": px, "high": px, "low": px,
                                            "close": px, "adj_close": px, "volume": 1000, "source": "t"}))
    con.close()
    monkeypatch.setenv("REGIME_UNIVERSE", ",".join(rets.columns))
    monkeypatch.setattr(extended, "run_extended", _with_cfg(extended.run_extended))
    extended.main(["--db", str(path)])
    out = capsys.readouterr().out
    assert "extended-history" in out and "onsets" in out and "Better than chance" in out
    con = db.connect(path, read_only=True)
    try:
        assert con.execute("SELECT DISTINCT kind FROM runs").fetchall() == [("extended",)]
    finally:
        con.close()


def _with_cfg(fn):
    def run(con, returns, *a, **k):
        return fn(con, returns, CFG, *a, **k)
    return run
