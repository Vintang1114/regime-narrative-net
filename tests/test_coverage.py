"""coverage: synthetic coverage check of the paired block AUC range. Offline, fast settings only."""

import numpy as np
import pandas as pd
import pytest

from regime_net import coverage, evaluate, holdout, uncertainty


def test_simulated_target_follows_label_rules():
    y, a, b = coverage.simulate(600, np.random.default_rng(1))
    assert len(y) == len(a) == len(b) == 600
    assert np.isnan(y[-coverage.HORIZON:]).all()
    known = y[np.isfinite(y)]
    assert set(np.unique(known)) <= {0.0, 1.0} and known.sum() > 0
    assert np.corrcoef(a, b)[0, 1] > 0.2      # the two models' noise is correlated


@pytest.mark.parametrize("n", [90, 250])
def test_fast_auc_matches_evaluate_auc(n):
    y, a, _ = coverage.simulate(n, np.random.default_rng(3))
    fast = coverage.resampled_auc(coverage.resample_counts(n), y, a)
    idx, known, yy = uncertainty.block_indices(n), np.isfinite(y), y > 0.5
    ref = [evaluate._auc(yy[r[known[r]]], a[r[known[r]]]) for r in idx[:300]]
    np.testing.assert_allclose(fast[:300], ref, equal_nan=True)


def test_percentile_range_matches_interval():
    vals = np.random.default_rng(0).normal(size=400)
    vals[:50] = np.nan
    idx = np.arange(400)[:, None]
    assert coverage.percentile_range(vals, 0.95) == pytest.approx(
        uncertainty.interval(lambda r: vals[r[0]], idx))
    vals[:250] = np.nan
    assert np.isnan(coverage.percentile_range(vals, 0.95)[0])


def test_run_coverage_is_seeded_and_shaped():
    t1 = coverage.run_coverage(sizes=(120,), n_trials=6, seed=5)
    t2 = coverage.run_coverage(sizes=(120,), n_trials=6, seed=5)
    pd.testing.assert_frame_equal(t1, t2)
    assert list(t1.index) == [(120, "95%"), (120, "corrected K=6")]
    assert t1.loc[(120, "corrected K=6"), "nominal_each_side"] == pytest.approx(
        (1 - holdout.corrected_level(6)) / 2)
    row = t1.loc[(120, "95%")]
    assert row["covers_0"] == pytest.approx(1 - row["above_0"] - row["below_0"])


def test_action_trigger():
    def table(above):
        return pd.DataFrame({"above_0": [above], "below_0": [0.01]},
                            index=pd.MultiIndex.from_tuples([(250, "95%")], names=["n", "level"]))
    assert coverage.action_triggered(table(0.06)) is True
    assert coverage.action_triggered(table(0.05)) is False
    assert coverage.action_triggered(table(0.06), n=2137) is None


def test_cli_small_run(capsys):
    coverage.main(["--sizes", "250", "--trials", "3"])
    out = capsys.readouterr().out
    assert out.startswith("SYNTHETIC ONLY") and "Pre-declared action" in out and "corrected K=6" in out
