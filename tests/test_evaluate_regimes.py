"""evaluate.regime_breakdown: exploratory AUC by realized-vol tercile (synthetic data only)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import evaluate

N_TRAIN, N_TEST = 300, 600


def _setup(seed=0, test_vol=None, pos_rate=0.2, end_day="2025-12-31"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end_day, periods=N_TRAIN + N_TEST)
    vol = pd.Series(rng.uniform(0.1, 0.4, len(idx)), index=idx)
    if test_vol is not None:
        vol.iloc[N_TRAIN:] = test_vol
    target = pd.Series((rng.random(len(idx)) < pos_rate).astype(float), index=idx)
    test = idx[N_TRAIN:]
    y = target.loc[test]
    preds = {
        "vol_spike_20d": pd.DataFrame({"score": rng.normal(size=N_TEST), "y": y}, index=test),
        "hankel_dmd_shift": pd.DataFrame({"score": rng.normal(size=N_TEST) + y, "y": y}, index=test),
    }
    return preds, target, vol


def test_cut_points_come_only_from_training_days():
    preds, target, vol = _setup()
    base = evaluate.regime_breakdown(preds, target, vol).attrs["cuts"]
    train = vol.iloc[:N_TRAIN].to_numpy()
    assert base == pytest.approx(tuple(np.quantile(train, [1 / 3, 2 / 3])))
    _, _, vol2 = _setup(test_vol=np.linspace(5.0, 9.0, N_TEST))
    moved = evaluate.regime_breakdown(preds, target, vol2)
    assert moved.attrs["cuts"] == base
    assert moved["n_days"].tolist() == [0, 0, N_TEST]     # all test days now in the high bucket


def test_buckets_partition_test_days():
    preds, target, vol = _setup()
    table = evaluate.regime_breakdown(preds, target, vol)
    assert len(table) == 3 and table["n_days"].sum() == N_TEST
    assert table["n_pos"].sum() == int(target.iloc[N_TRAIN:].sum())
    c1, c2 = table.attrs["cuts"]
    v = vol.iloc[N_TRAIN:]
    assert table["n_days"].tolist() == [(v <= c1).sum(), ((v > c1) & (v <= c2)).sum(), (v > c2).sum()]


def test_bucket_with_too_few_events_is_flagged():
    preds, target, vol = _setup()
    test = vol.index[N_TRAIN:]
    c1 = evaluate.regime_breakdown(preds, target, vol).attrs["cuts"][0]
    low = test[vol.loc[test].to_numpy() <= c1]
    target.loc[low[5:]] = 0.0                              # at most 5 positives left in the low bucket
    for p in preds.values():
        p["y"] = target.loc[test]
    table = evaluate.regime_breakdown(preds, target, vol)
    row = table.iloc[0]
    assert row["n_pos"] < evaluate.REGIME_MIN_POSITIVES and row["note"] == "too few events"
    assert np.isnan(row["hankel_dmd_shift auc"]) and np.isnan(row["diff"])
    assert (table.iloc[1:]["note"] == "").all() and table.iloc[1:]["diff"].notna().all()
    printed = evaluate.format_regimes(table, list(preds))
    assert printed.iloc[0]["hankel_dmd_shift AUC"] == "too few events"


def test_paired_difference_is_zero_for_identical_models():
    preds, target, vol = _setup()
    preds["hankel_dmd_shift"] = preds["vol_spike_20d"].copy()
    table = evaluate.regime_breakdown(preds, target, vol)
    assert (table["note"] == "").all()
    assert (table[["diff", "diff_lo", "diff_hi"]].to_numpy() == 0).all()


def test_holdout_end_is_respected():
    preds, target, vol = _setup(end_day="2026-06-30")
    test = preds["vol_spike_20d"].index
    assert test[-1] > pd.Timestamp("2025-12-31")
    table = evaluate.regime_breakdown(preds, target, vol)
    assert table["n_days"].sum() == int((test <= pd.Timestamp("2025-12-31")).sum())
    early = evaluate.regime_breakdown(preds, target, vol, end=date(2025, 6, 30))
    assert early["n_days"].sum() == int((test <= pd.Timestamp("2025-06-30")).sum())


def test_run_evaluation_attaches_regimes(con, synthetic_returns):
    cfg = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                     score_lookback=120, score_min_periods=40)
    results = evaluate.run_evaluation(con, synthetic_returns(n=800, crash_at=600), cfg)
    table = results["vol_spike_20d"]["regimes"]
    assert all(r["regimes"] is table for r in results.values())
    assert table["n_days"].sum() == results["vol_spike_20d"]["n_test_days"]
