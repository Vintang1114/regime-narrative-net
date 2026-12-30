"""Market picker on the Warning models tab (idea 51) and the calibration panel (idea 37)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from regime_net import app, boosting, crossasset, db, incremental, markets
from regime_net.config import DEFAULT_DATA_START
from regime_net.holdout import DEFAULT_END, MIN_ONSETS

APP = str(Path(app.__file__))
CROSS = ("HYG", "LQD", "UUP")


@pytest.fixture
def run_app(monkeypatch, tmp_path):
    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "test.duckdb"))
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD")
    monkeypatch.setenv("EVAL_START_DATE", "")
    return lambda: AppTest.from_file(APP, default_timeout=120).run()


def _write_prices(path, rets):
    levels = 100 * np.exp(rets.cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    con = db.connect(path)
    db.upsert_prices(con, prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1,
                                        source="synthetic"))
    con.close()


def _loaded(path):
    con = db.connect(path, read_only=True)
    try:
        return db.load_log_returns(con, start=DEFAULT_DATA_START)
    finally:
        con.close()


def _with_cross(rets, seed=1):
    rng = np.random.default_rng(seed)
    extra = pd.DataFrame(rng.normal(0, 0.004, (len(rets), len(CROSS))), index=rets.index, columns=list(CROSS))
    extra["HYG"] += 0.5 * rets["SPY"]
    return pd.concat([rets, extra], axis=1)


def _warnings_tab(at):
    return at.tabs[app.TABS.index("Warning models")]


# --------------------------------------------------------------------------- market picker


def test_market_picker_defaults_to_spy_and_keeps_spy_view(run_app, synthetic_returns, tmp_path):
    _write_prices(tmp_path / "test.duckdb", synthetic_returns(n=1000, crash_at=850))
    at = run_app()
    assert not at.exception
    box = at.selectbox(key=app.MARKET_KEY)
    assert box.value == "SPY"
    assert list(box.options) == ["SPY", "QQQ", "IWM", "EEM", "TLT", "HYG", "GLD"]
    tab = _warnings_tab(at)
    heads = [s.value for s in tab.subheader]
    assert heads == ["Which model warns best?", "Details", "Scores over time", "Past stress episodes",
                     "By market condition (exploratory)"]
    assert [m.label for m in tab.metric] == list(app.MODEL_NAMES.values())
    assert len(tab.expander) == 3


def test_market_picker_shows_markets_results(run_app, synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    assert rets.index[-1] > pd.Timestamp(DEFAULT_END)
    _write_prices(tmp_path / "test.duckdb", rets)
    at = run_app()
    at.selectbox(key=app.MARKET_KEY).set_value("QQQ").run()
    assert not at.exception
    tab = _warnings_tab(at)
    assert [s.value for s in tab.subheader] == ["Warning models with QQQ as the target"]
    assert not tab.metric and not tab.expander             # none of the SPY view

    loaded = _loaded(tmp_path / "test.duckdb")
    res = markets.run_market(loaded.loc[: pd.Timestamp(DEFAULT_END)], "QQQ")
    expected = {"market": "QQQ", "summary": markets.summary(res), "chance": res["chance"],
                "data_start": DEFAULT_DATA_START, "end": DEFAULT_END}
    table = tab.dataframe[0].value
    pd.testing.assert_frame_equal(table, app.market_table(expected))
    assert list(table.index) == list(app.MODEL_NAMES.values())
    m = res["models"]["hankel_dmd_shift"]
    gain = table.loc["DMD shift score", "AUC gain over QQQ volatility spike"]
    assert gain.startswith(f"{m['auc_gain']:+.3f}")
    assert table.loc["Volatility spike", "Verdict"] == "Baseline"
    verdict = markets.summary(res)["verdict_auc_gain"]["hankel_dmd_shift"]
    assert table.loc["DMD shift score", "Verdict"] == app.VERDICT_WORDS[verdict]
    captions = [c.value for c in tab.caption]
    n = res["n_onsets"]
    assert any(c.startswith(f"QQQ: {n} shift") and DEFAULT_END.isoformat() in c for c in captions)
    assert (n < MIN_ONSETS) == any("inconclusive" in c for c in captions)
    if n < MIN_ONSETS:
        assert table["Shifts caught (share, 95% range)"].str.endswith("(inconclusive)").all()
    assert app.CHANCE_CAPTION in captions

    at.selectbox(key=app.MARKET_KEY).set_value("SPY").run()
    assert "Which model warns best?" in [s.value for s in _warnings_tab(at).subheader]


def test_market_without_prices_shows_info(run_app, synthetic_returns, tmp_path):
    _write_prices(tmp_path / "test.duckdb", synthetic_returns(n=1000, crash_at=850))
    at = run_app()
    at.selectbox(key=app.MARKET_KEY).set_value("IWM").run()
    assert not at.exception
    tab = _warnings_tab(at)
    assert any("no IWM prices" in i.value for i in tab.info)


def _fake_market(n_onsets):
    m = {"auc": 0.6, "auc_lo": 0.5, "auc_hi": 0.7, "auc_gain": 0.0, "auc_gain_lo": 0.0, "auc_gain_hi": 0.0,
         "event_recall": 0.5, "event_recall_lo": 0.2, "event_recall_hi": 0.8, "n_events": n_onsets}
    dmd = {**m, "auc_gain": 0.05, "auc_gain_lo": 0.01, "auc_gain_hi": 0.09}
    return {"market": "TLT", "chance": pd.DataFrame(), "data_start": DEFAULT_DATA_START, "end": DEFAULT_END,
            "summary": {"n_onsets": n_onsets, "n_folds": 3,
                        "models": {"vol_spike_20d": m, "hankel_dmd_shift": dmd, "dmd_recon_error": dmd},
                        "verdict_auc_gain": {"hankel_dmd_shift": "success", "dmd_recon_error": "success"}}}


def test_event_claims_inconclusive_under_min_onsets():
    few, enough = _fake_market(MIN_ONSETS - 1), _fake_market(MIN_ONSETS)
    t = app.market_table(few)
    assert t["Shifts caught (share, 95% range)"].str.endswith("(inconclusive)").all()
    assert t["Chance check"].str.endswith("(inconclusive)").all()
    assert "inconclusive" in app.market_caption(few)
    t = app.market_table(enough)
    assert not t.map(lambda v: "(inconclusive)" in v).any().any()
    assert "inconclusive" not in app.market_caption(enough)
    assert t.loc["DMD shift score", "Verdict"] == app.VERDICT_WORDS["success"]
    assert t.loc["DMD shift score", "AUC gain over TLT volatility spike"] == "+0.050 (+0.010 to +0.090)"


# --------------------------------------------------------------------------- calibration


def test_reliability_bins_and_brier_by_hand():
    p = pd.Series([0.05, 0.08, 0.15, 0.95, 1.0])
    y = pd.Series([0.0, 1.0, 0.0, 1.0, 1.0])
    r = app.reliability(p, y)
    assert list(r["bin"]) == ["0.0–0.1", "0.1–0.2", "0.9–1.0"]
    assert r["days"].tolist() == [2, 1, 2]
    np.testing.assert_allclose(r["predicted"], [0.065, 0.15, 0.975])
    np.testing.assert_allclose(r["realized"], [0.5, 0.0, 1.0])
    expected = np.mean([0.05**2, 0.92**2, 0.15**2, 0.05**2, 0.0])
    assert app.brier(p, y) == pytest.approx(expected)
    assert np.isnan(app.brier(pd.Series([], dtype=float), pd.Series([], dtype=float)))


def test_calibration_preds_match_modules_and_stop_at_cut(synthetic_returns):
    rets = _with_cross(synthetic_returns(n=2100, crash_at=800))
    rets.index = pd.bdate_range("2018-01-01", periods=len(rets), name="ts")
    assert rets.index[-1] > pd.Timestamp(DEFAULT_END)
    cfg = app.evaluate.WalkForwardConfig()
    preds, skipped = app.calibration_preds(rets, cfg)
    assert not skipped
    assert set(preds) == set(app.CALIBRATION_NAMES)
    for f in preds.values():
        assert len(f) and f.index.max() <= pd.Timestamp(DEFAULT_END) and f["y"].notna().all()

    cut = rets.loc[: pd.Timestamp(DEFAULT_END)]
    inc = incremental.run_incremental(cut, cfg)["preds"].dropna(subset=["y"])
    for k in ("A", "B"):
        pd.testing.assert_series_equal(preds[f"incremental_{k}"]["p"], inc[f"p_{k}"].dropna(),
                                       check_names=False)
    cross = crossasset.run_crossasset(cut, cfg)["preds"].dropna(subset=["y", "p_B"])
    pd.testing.assert_series_equal(preds["crossasset_B"]["p"], cross["p_B"], check_names=False)
    boost = boosting.run_boosting(cut, cfg)["preds"].dropna(subset=["y", "score"])
    pd.testing.assert_series_equal(preds[boosting.MODEL]["p"], boost["score"], check_names=False)


def test_calibration_skips_boosting_without_sklearn_and_crossasset_without_symbols(synthetic_returns,
                                                                                  monkeypatch):
    real = importlib.util.find_spec
    # The AppTest script is a fresh copy of app.py, so hide sklearn from the import system itself.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "sklearn" else
                        real(name, *a))
    monkeypatch.setattr(boosting, "_classifier", lambda: pytest.fail("boosting must not be fitted"))
    preds, skipped = app.calibration_preds(synthetic_returns(n=1000, crash_at=850),
                                           app.evaluate.WalkForwardConfig())
    assert set(preds) == {"incremental_A", "incremental_B"}
    assert "scikit-learn" in skipped[boosting.MODEL]
    assert "HYG" in skipped["crossasset_B"]


def test_findings_tab_shows_calibration_panel(run_app, synthetic_returns, tmp_path, monkeypatch):
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD,HYG,LQD,UUP")
    _write_prices(tmp_path / "test.duckdb", _with_cross(synthetic_returns(n=1000, crash_at=700)))
    at = run_app()
    assert not at.exception
    tab = at.tabs[app.TABS.index("Research findings")]
    assert "Are the predicted probabilities right? (calibration)" in [s.value for s in tab.subheader]
    table = tab.dataframe[-1].value
    assert list(table.index) == list(app.CALIBRATION_NAMES.values())
    loaded = _loaded(tmp_path / "test.duckdb")
    preds, _ = app.calibration_preds(loaded, app.evaluate.WalkForwardConfig())
    for name, f in preds.items():
        assert table.loc[app.CALIBRATION_NAMES[name], "Brier score (lower is better)"] == \
            f"{app.brier(f['p'], f['y']):.4f}"
    assert len(tab.metric) == 3                                # the calibration panel adds no metrics


def test_findings_tab_without_sklearn_skips_boosting_cleanly(run_app, synthetic_returns, tmp_path,
                                                             monkeypatch):
    real = importlib.util.find_spec
    # The AppTest script is a fresh copy of app.py, so hide sklearn from the import system itself.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "sklearn" else
                        real(name, *a))
    _write_prices(tmp_path / "test.duckdb", synthetic_returns(n=1000, crash_at=700))
    at = run_app()
    assert not at.exception
    tab = at.tabs[app.TABS.index("Research findings")]
    assert list(tab.dataframe[-1].value.index) == ["Volatility only (A)", "Volatility + DMD (B)"]
    captions = [c.value for c in tab.caption]
    assert any(c.startswith("Boosting not shown: scikit-learn") for c in captions)
    assert any(c.startswith("Volatility + cross-asset (B) not shown") for c in captions)
