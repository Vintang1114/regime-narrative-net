"""crossasset: do HYG-LQD, UUP and SPY-TLT correlation features add AUC on top of vol_spike_20d?

Offline, synthetic data only.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import crossasset, db, evaluate, holdout
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _with_cross(rets: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = rets.copy()
    for sym in ("HYG", "LQD", "UUP"):
        out[sym] = rng.normal(0, 0.004, len(out)) + (0.3 * out["SPY"] if sym == "HYG" else 0.0)
    return out


def test_features_match_hand_computation():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=120)
    rets = pd.DataFrame(rng.normal(0, 0.01, (120, 5)), index=idx, columns=["SPY", "TLT", "HYG", "LQD", "UUP"])
    f = crossasset.cross_asset_features(rets)
    t = 100
    w20, w60 = rets.iloc[t - 19:t + 1], rets.iloc[t - 59:t + 1]
    assert f["credit_gap_20d"].iloc[t] == pytest.approx(w20["HYG"].sum() - w20["LQD"].sum())
    assert f["dollar_20d"].iloc[t] == pytest.approx(w20["UUP"].sum())
    assert f["spy_tlt_corr_60d"].iloc[t] == pytest.approx(np.corrcoef(w60["SPY"], w60["TLT"])[0, 1])
    assert f["credit_gap_20d"].iloc[:19].isna().all() and f["spy_tlt_corr_60d"].iloc[:59].isna().all()


def test_missing_symbol_raises(synthetic_returns):
    with pytest.raises(ValueError, match="HYG"):
        crossasset.cross_asset_features(synthetic_returns(n=200, crash_at=100))


def test_no_lookahead_features_ignore_later_data(synthetic_returns):
    rets = _with_cross(synthetic_returns(n=900, crash_at=600))
    base = crossasset.build_features(rets, CFG)
    cut = base.index[len(base) // 2]
    perturbed = rets.copy()
    later = perturbed.index > cut
    perturbed.loc[later] = np.random.default_rng(7).normal(0, 0.05, (later.sum(), rets.shape[1]))
    raw, raw2 = crossasset.cross_asset_features(rets), crossasset.cross_asset_features(perturbed)
    pd.testing.assert_frame_equal(raw.loc[:cut], raw2.loc[:cut])
    after = crossasset.build_features(perturbed, CFG)
    pd.testing.assert_frame_equal(base.loc[:cut], after.loc[:cut])


def test_informative_cross_feature_raises_auc():
    rng = np.random.default_rng(0)
    n = 900
    idx = pd.bdate_range("2015-01-01", periods=n)
    feats = pd.DataFrame(rng.normal(size=(n, 4)), index=idx, columns=list(crossasset.FEATURE_SETS["B"]))
    logit = -2.0 + 0.3 * feats["vol_spike_20d"] + 1.5 * feats["credit_gap_20d"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float), index=idx)
    preds, folds = crossasset.incremental_walk_forward(feats, y, 20, 300, 60,
                                                       feature_sets=crossasset.FEATURE_SETS)
    res = crossasset.compare(preds)
    assert res["auc_diff"] > 0.1 and res["auc_diff_lo"] > 0
    assert set(folds[0]["coef_B"]) == set(crossasset.FEATURE_SETS["B"])


def test_run_stops_at_default_end(synthetic_returns):
    rets = _with_cross(synthetic_returns(n=1000, crash_at=600))
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")   # runs into 2026
    res = crossasset.run_crossasset(rets, CFG)
    assert res["n_folds"] > 0 and res["preds"].index.max() <= pd.Timestamp(holdout.DEFAULT_END)
    assert {"auc_A", "auc_B", "auc_diff", "auc_diff_lo", "auc_diff_hi"} <= set(res)
    assert res["preds"][["p_A", "p_B"]].notna().all().all()
    with pytest.raises(ValueError, match="holdout"):
        crossasset.run_crossasset(rets, CFG, end=date(2026, 3, 1))


def test_cli_logs_one_run(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = _with_cross(synthetic_returns(n=1000, crash_at=600))
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setattr(crossasset.db, "load_log_returns", lambda con, universe, **_: rets)
    monkeypatch.setattr(crossasset, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    crossasset.main(["--db", str(path), "--min-train", "300", "--step", "60",
                     "--window", "40", "--delays", "3", "--test-start", "2020-06-01"])
    out = capsys.readouterr().out
    assert "B - A" in out and "Verdict" in out and "Chance check of alerts: skipped" in out
    assert "Within-fold AUC (post-hoc diagnostic" in out
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status FROM runs")
    finally:
        con.close()
    assert row == ("crossasset", "ok")


def test_idea_is_declared_in_holdout_log():
    row = holdout.logged_ideas()[crossasset.IDEA_ID]
    assert "C=1.0" in row["rules"] and "2025-12-31" in row["rules"]
    assert not row["holdout look date"] and not row["result"]
    assert crossasset.IDEA_ID in holdout.reading_rules()
