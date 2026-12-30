"""foldauc: within-fold AUC, a post-hoc diagnostic. Offline, synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from regime_net import crossasset, evaluate, foldauc, incremental
from regime_net.evaluate import _auc


def _shifted_folds(n_folds=4, per_fold=50, seed=0):
    """Scores rank perfectly inside each fold, but each fold's scores are shifted by a different intercept.

    Later folds sit lower, and their positives fall below the earlier folds' negatives.
    """
    rng = np.random.default_rng(seed)
    y, s, f = [], [], []
    for k in range(n_folds):
        yk = rng.random(per_fold) < 0.3
        yk[:2] = [True, False]                       # both classes in every fold
        sk = np.where(yk, 1.0, 0.0) + rng.uniform(0, 0.5, per_fold) - 3.0 * k
        y.append(yk), s.append(sk), f.append(np.full(per_fold, k))
    return np.concatenate(y), np.concatenate(s), np.concatenate(f)


def test_shifted_intercepts_pooled_drops_within_fold_is_one():
    y, s, f = _shifted_folds()
    pooled = _auc(y, s)
    res = foldauc.within_fold_auc(y, s, f)
    assert pooled < 0.8
    assert res["auc"] == pytest.approx(1.0)
    assert res["n_folds_used"] == 4 and res["n_folds_skipped"] == 0


def test_weights_are_positive_negative_pairs():
    y = np.array([1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1], dtype=bool)
    s = np.array([.9, .1, .2, .8, .7, .3, .6, .5, .4, .45, .55, .35])
    f = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    a0, a1 = _auc(y[f == 0], s[f == 0]), _auc(y[f == 1], s[f == 1])
    w0, w1 = 2 * 4, 3 * 3
    assert foldauc.within_fold_auc(y, s, f)["auc"] == pytest.approx((w0 * a0 + w1 * a1) / (w0 + w1))


def test_single_class_fold_is_skipped_and_counted():
    y, s, f = _shifted_folds(n_folds=3)
    y = np.concatenate([y, np.zeros(20, dtype=bool)])
    s = np.concatenate([s, np.linspace(-50, 50, 20)])
    f = np.concatenate([f, np.full(20, 9)])
    res = foldauc.within_fold_auc(y, s, f)
    assert res["auc"] == pytest.approx(1.0)
    assert res["n_folds_used"] == 3 and res["n_folds_skipped"] == 1


def test_no_usable_fold_is_nan():
    res = foldauc.within_fold_auc(np.array([True, True, False]), np.array([1.0, 2.0, 3.0]),
                                  np.array([0, 0, 1]))
    assert np.isnan(res["auc"]) and res["n_folds_used"] == 0 and res["n_folds_skipped"] == 2


def test_within_fold_compare_on_preds():
    y, s, f = _shifted_folds()
    rng = np.random.default_rng(1)
    preds = pd.DataFrame({"y": y.astype(float), "fold": f, "p_A": s, "p_B": rng.normal(size=y.size)})
    preds.loc[preds.index[:3], "p_B"] = np.nan        # rows compare() would drop
    res = foldauc.within_fold_compare(preds)
    assert res["label"] == "post-hoc diagnostic"
    assert res["auc_A"] == pytest.approx(1.0)
    assert res["auc_diff"] == pytest.approx(res["auc_B"] - res["auc_A"])
    assert res["n_folds_used"] == 4 and res["n_folds_skipped"] == 0
    assert "post-hoc diagnostic" in foldauc.describe(res)[0]


def test_pooled_verdict_keys_are_unchanged(synthetic_returns):
    """The run adds one nested within_fold entry; every pooled number is exactly compare(preds)."""
    cfg = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                     score_lookback=120, score_min_periods=40)
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    res = incremental.run_incremental(rets, cfg)
    pooled = incremental.compare(res["preds"])
    assert "within_fold" not in pooled
    for k, v in pooled.items():
        assert res[k] == v or (np.isnan(res[k]) and np.isnan(v))
    assert res["within_fold"]["label"] == "post-hoc diagnostic"
    assert set(res) - set(pooled) == {"idea", "end", "n_folds", "within_fold", "same_rows",
                                     "folds", "preds"}


def test_crossasset_reports_within_fold():
    rng = np.random.default_rng(0)
    n = 900
    idx = pd.bdate_range("2015-01-01", periods=n)
    feats = pd.DataFrame(rng.normal(size=(n, 4)), index=idx, columns=list(crossasset.FEATURE_SETS["B"]))
    logit = -2.0 + 0.3 * feats["vol_spike_20d"] + 1.5 * feats["credit_gap_20d"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float), index=idx)
    preds, _ = crossasset.incremental_walk_forward(feats, y, 20, 300, 60,
                                                   feature_sets=crossasset.FEATURE_SETS)
    res = foldauc.within_fold_compare(preds)
    assert res["auc_diff"] > 0.1
    assert res["n_folds_used"] + res["n_folds_skipped"] == preds["fold"].nunique()
