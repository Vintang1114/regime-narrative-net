"""incremental: does hankel_dmd_shift add AUC on top of vol_spike_20d? Offline, synthetic data only."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from regime_net import db, evaluate, holdout, incremental
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _toy(n=900, seed=0, informative=True):
    """x1 weakly predicts y; x2 strongly predicts y when ``informative``."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    logit = -2.0 + 0.3 * x1 + (1.5 * x2 if informative else 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    feats = pd.DataFrame({"vol_spike_20d": x1, "hankel_dmd_shift": x2}, index=idx)
    return feats, pd.Series(y, index=idx)


def test_fit_logistic_matches_direct_minimization():
    rng = np.random.default_rng(1)
    X = rng.normal(3.0, 2.0, size=(400, 2))
    y = (rng.random(400) < 1 / (1 + np.exp(-(X[:, 0] - 3)))).astype(float)
    m = incremental.fit_logistic(X, y, c=1.0)
    Z = (X - X.mean(0)) / X.std(0)

    def obj(b):
        eta = b[0] + Z @ b[1:]
        return 0.5 * b[1:] @ b[1:] + np.sum(np.logaddexp(0, eta) - y * eta)

    ref = minimize(obj, np.zeros(3), method="BFGS", options={"gtol": 1e-10}).x
    assert np.allclose([m.intercept, *m.coef], ref, atol=1e-4)
    assert np.allclose(m.predict(X), 1 / (1 + np.exp(-(ref[0] + Z @ ref[1:]))), atol=1e-5)


def test_fit_logistic_single_class_is_constant():
    X = np.arange(10.0)[:, None]
    p = incremental.fit_logistic(X, np.zeros(10)).predict(X)
    assert np.allclose(p, p[0]) and p[0] < 1e-5


def test_folds_match_evaluate_walk_forward():
    feats, y = _toy()
    _, wf_folds = evaluate.walk_forward(feats["vol_spike_20d"], y, 20, 300, 60)
    rows = incremental.fold_rows(feats.index, 20, 300, 60)
    assert len(rows) == len(wf_folds)
    for (tr, te), f in zip(rows, wf_folds, strict=True):
        assert tr.stop == f["n_train"]
        assert feats.index[te.start] == f["test_start"] and feats.index[te.stop - 1] == f["test_end"]


def test_no_lookahead_training_rows_precede_test_rows():
    feats, y = _toy()
    horizon = 20
    rows = incremental.fold_rows(feats.index, horizon, 300, 60, test_start=date(2016, 6, 1))
    assert rows
    for tr, te in rows:
        assert tr.stop <= te.start - horizon                     # purge: last labels still unknown
        assert feats.index[tr.stop - 1] < feats.index[te.start]  # every training row is earlier

    # Changing everything after a fold's test window must not change that fold's predictions.
    preds, _ = incremental.incremental_walk_forward(feats, y, horizon, 300, 60)
    cut = preds.index[preds["fold"] == 2][-1]
    f2, y2 = feats.copy(), y.copy()
    later = f2.index > cut
    f2.loc[later] = np.random.default_rng(9).normal(size=(later.sum(), 2)) * 50
    y2.loc[later] = 1 - y2.loc[later]
    preds2, _ = incremental.incremental_walk_forward(f2, y2, horizon, 300, 60)
    early = preds.index <= cut
    pd.testing.assert_frame_equal(preds.loc[early], preds2.loc[early])


def test_informative_second_feature_raises_auc():
    feats, y = _toy(informative=True)
    preds, folds = incremental.incremental_walk_forward(feats, y, 20, 300, 60)
    res = incremental.compare(preds)
    assert res["auc_diff"] > 0.1 and res["auc_diff_lo"] > 0
    assert res["auc_B"] == pytest.approx(res["auc_A"] + res["auc_diff"])
    assert set(folds[0]["coef_B"]) == {"vol_spike_20d", "hankel_dmd_shift"}


def test_noise_second_feature_range_covers_zero():
    feats, y = _toy(informative=False, seed=3)
    preds, _ = incremental.incremental_walk_forward(feats, y, 20, 300, 60)
    res = incremental.compare(preds)
    assert res["auc_diff_lo"] <= 0 <= res["auc_diff_hi"]


def test_run_incremental_stops_at_default_end(synthetic_returns, monkeypatch):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")   # runs into 2026
    seen = []
    real = incremental.model_scores

    def spy(r, *a, **k):
        seen.append(r.index[-1])
        return real(r, *a, **k)

    monkeypatch.setattr(incremental, "model_scores", spy)
    res = incremental.run_incremental(rets, CFG)
    assert seen == [pd.Timestamp(holdout.DEFAULT_END)]
    assert res["n_folds"] > 0 and res["preds"].index.max() <= pd.Timestamp(holdout.DEFAULT_END)
    assert {"auc_A", "auc_B", "auc_diff", "auc_diff_lo", "auc_diff_hi"} <= set(res)
    with pytest.raises(ValueError, match="holdout"):
        incremental.run_incremental(rets, CFG, end=date(2026, 3, 1))


def test_cli_logs_one_run(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setattr(incremental.db, "load_log_returns", lambda con, universe, **_: rets)
    monkeypatch.setattr(incremental, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    incremental.main(["--db", str(path), "--min-train", "300", "--step", "60",
                      "--window", "40", "--delays", "3", "--test-start", "2020-06-01"])
    out = capsys.readouterr().out
    assert "B - A" in out and "Verdict" in out
    assert "Within-fold AUC (post-hoc diagnostic" in out
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status FROM runs")
    finally:
        con.close()
    assert row == ("incremental_auc", "ok")


def test_idea_is_declared_in_holdout_log():
    row = holdout.logged_ideas()[incremental.IDEA_ID]
    assert "C=1.0" in row["rules"] and "2025-12-31" in row["rules"]
    assert not row["holdout look date"] and not row["result"]
