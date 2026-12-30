"""boosting: gradient boosting warning model (ideas 35 and 36). Offline, synthetic data only."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import boosting, db, evaluate, holdout, labels
from regime_net.config import Settings

pytest.importorskip("sklearn")

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _toy(n=900, seed=0, informative=True):
    """Random features; ``vol_spike_20d`` weakly and ``ret_20d`` strongly predict y when ``informative``."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    X = pd.DataFrame(rng.normal(size=(n, len(boosting.FEATURES))), index=idx, columns=boosting.FEATURES)
    logit = -1.5 + 0.3 * X["vol_spike_20d"] + (1.5 * X["ret_20d"] if informative else 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return X, pd.Series(y, index=idx)


def test_spec_is_fixed():
    assert boosting.PARAMS == {"max_depth": 2, "max_iter": 100, "learning_rate": 0.05,
                               "min_samples_leaf": 50, "random_state": 0, "early_stopping": False}
    clf = boosting._classifier()
    assert clf.get_params()["max_depth"] == 2 and clf.get_params()["min_samples_leaf"] == 50


def test_idea_is_declared_in_holdout_log():
    row = holdout.logged_ideas()[boosting.IDEA_ID]
    rules = row["rules"]
    for token in ("max_depth=2", "max_iter=100", "learning_rate=0.05", "min_samples_leaf=50",
                  "random_state=0", "no tuning ever", "2025-12-31"):
        assert token in rules
    assert not row["holdout look date"] and not row["result"]


def test_folds_match_evaluate_walk_forward():
    X, y = _toy()
    _, wf_folds = evaluate.walk_forward(X["vol_spike_20d"], y, 20, 300, 60, test_start=date(2016, 3, 1))
    preds, folds = boosting.boosting_walk_forward(X, y, 20, 300, 60, test_start=date(2016, 3, 1))
    rows = boosting.fold_rows(X.index, 20, 300, 60, test_start=date(2016, 3, 1))
    assert len(rows) == len(wf_folds) == len(folds) > 0
    for (tr, te), f, g in zip(rows, wf_folds, folds, strict=True):
        assert tr.stop == f["n_train"]
        for key in ("train_end", "test_start", "test_end"):
            assert g[key] == f[key]
        assert X.index[te.start] == f["test_start"] and X.index[te.stop - 1] == f["test_end"]
    wf_preds, _ = evaluate.walk_forward(X["vol_spike_20d"], y, 20, 300, 60, test_start=date(2016, 3, 1))
    assert preds.index.equals(wf_preds.index)
    assert (preds["fold"].to_numpy() == wf_preds["fold"].to_numpy()).all()


def test_informative_feature_beats_baseline():
    X, y = _toy(informative=True)
    preds, _ = boosting.boosting_walk_forward(X, y, 20, 300, 60)
    res = boosting.compare(preds, X["vol_spike_20d"])
    assert res["auc"] > 0.7 and res["auc_gain_lo"] > 0
    assert res["auc"] == pytest.approx(res["auc_base"] + res["auc_gain"])


def test_shuffled_label_control_covers_half():
    X, y = _toy(informative=True, seed=4)
    y_shuf = pd.Series(np.random.default_rng(11).permutation(y.to_numpy()), index=y.index)
    preds, _ = boosting.boosting_walk_forward(X, y_shuf, 20, 300, 60)
    res = boosting.compare(preds, X["vol_spike_20d"])
    assert res["n_days"] > 500
    assert res["auc_lo"] <= 0.5 <= res["auc_hi"]


def test_price_features_are_causal(synthetic_returns):
    rets = synthetic_returns(n=700, crash_at=450)
    feats = boosting.price_features(rets)
    cut = rets.index[400]
    r2 = rets.copy()
    later = r2.index > cut
    r2.loc[later] = np.random.default_rng(5).normal(0, 0.05, size=(later.sum(), r2.shape[1]))
    feats2 = boosting.price_features(r2)
    pd.testing.assert_frame_equal(feats.loc[:cut], feats2.loc[:cut])
    assert not feats.loc[later].equals(feats2.loc[later])


def test_no_lookahead_features_and_fold_fits(synthetic_returns):
    """Perturbing prices after t changes no feature at or before t, and no fold fit tested before t."""
    rets = synthetic_returns(n=1100, crash_at=450)
    res = boosting.run_boosting(rets, CFG)
    preds, folds = res["preds"], res["folds"]
    k = 4
    assert len(folds) > k + 2
    # Folds 2..4 really fit a model (positives in training, non-constant scores), so the check bites.
    for f in folds[2:k + 1]:
        assert f["n_train_pos"] > 0 and preds.loc[preds["fold"] == f["fold"], "score"].nunique() > 1
    cut = folds[k]["test_end"]
    r2 = rets.copy()
    later = r2.index > cut
    r2.loc[later] = np.random.default_rng(7).normal(-0.01, 0.04, size=(later.sum(), r2.shape[1]))

    f1, f2 = boosting.build_features(rets, CFG), boosting.build_features(r2, CFG)
    pd.testing.assert_frame_equal(f1.loc[:cut], f2.loc[:cut])

    res2 = boosting.run_boosting(r2, CFG)
    early = preds.index <= cut
    cols = ["score", "threshold", "alert", "fold"]
    pd.testing.assert_frame_equal(preds.loc[early, cols], res2["preds"].loc[res2["preds"].index <= cut, cols])
    for a, b in zip(folds[:k + 1], res2["folds"][:k + 1], strict=True):
        assert a == b
    assert not preds.loc[~early, "score"].equals(res2["preds"].loc[res2["preds"].index > cut, "score"])


def test_no_lookahead_training_rows_precede_test_rows():
    X, y = _toy()
    for tr, te in boosting.fold_rows(X.index, 20, 300, 60):
        assert tr.stop <= te.start - 20
        assert X.index[tr.stop - 1] < X.index[te.start]


def test_single_class_training_is_constant():
    X, _ = _toy(n=500)
    y = pd.Series(0.0, index=X.index)
    preds, folds = boosting.boosting_walk_forward(X, y, 20, 300, 60)
    assert np.allclose(preds["score"], 0.0) and not preds["alert"].any()
    assert all(f["n_train_pos"] == 0 for f in folds)


def test_run_boosting_stops_at_default_end(synthetic_returns, monkeypatch):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")   # runs into 2026
    seen = []
    real = boosting.model_scores

    def spy(r, *a, **k):
        seen.append(r.index[-1])
        return real(r, *a, **k)

    monkeypatch.setattr(boosting, "model_scores", spy)
    res = boosting.run_boosting(rets, CFG)
    assert seen == [pd.Timestamp(holdout.DEFAULT_END)]
    assert res["n_folds"] > 0 and res["preds"].index.max() <= pd.Timestamp(holdout.DEFAULT_END)
    assert {"auc", "auc_base", "auc_gain", "auc_gain_lo", "auc_gain_hi"} <= set(res)
    assert res["chance"] is not None
    assert {r["model"] for r in res["chance"]} == {boosting.MODEL, boosting.BASELINE}
    with pytest.raises(ValueError, match="holdout"):
        boosting.run_boosting(rets, CFG, end=date(2026, 3, 1))


def test_uses_frozen_labels(synthetic_returns, monkeypatch):
    rets = synthetic_returns(n=900, crash_at=600)
    specs = []
    real = labels.build_labels
    monkeypatch.setattr(boosting.labels, "build_labels", lambda r, s: specs.append(s) or real(r, s))
    boosting.run_boosting(rets, CFG)
    assert specs == [labels.FROZEN_SPEC]


def test_cli_logs_one_boosting_run(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setattr(boosting.db, "load_log_returns", lambda con, universe, **_: rets)
    monkeypatch.setattr(boosting, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    boosting.main(["--db", str(path), "--min-train", "300", "--step", "60",
                   "--window", "40", "--delays", "3", "--test-start", "2020-06-01"])
    out = capsys.readouterr().out
    assert "auc_gain" in out and "Verdict" in out
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status FROM runs")
    finally:
        con.close()
    assert row == ("boosting", "ok")
