"""power: synthetic power check of the paired block AUC range. Offline, tiny settings only."""

import numpy as np
import pandas as pd
import pytest

from regime_net import coverage, evaluate, power


def test_onsets_placed_exactly_with_full_target_windows():
    rng = np.random.default_rng(0)
    for _ in range(20):
        onset, stress = power.place_onsets(1772, 6, rng)
        y = coverage.onset_target(onset, stress)
        assert onset.sum() == 6
        assert np.nansum(y) == 6 * coverage.HORIZON          # 120 positive days, none lost to stress
        assert np.isnan(y[-coverage.HORIZON:]).all()
    with pytest.raises(ValueError):
        power.place_onsets(200, 6, rng)


def test_lag_weights_match_brute_force():
    y, _, _ = power.simulate(300, 3, np.random.default_rng(1), gains=(0.0,))
    w, sd = power.lag_weights(y)
    pos, neg = np.flatnonzero(y > 0.5), np.flatnonzero(y <= 0.5)
    lag = np.abs(pos[:, None] - neg[None, :]).ravel()
    counts = np.bincount(lag, minlength=300)[1:]
    np.testing.assert_allclose(w, counts[counts > 0])
    assert w.sum() == len(pos) * len(neg)
    np.testing.assert_allclose(sd, np.sqrt(2 * (1 - coverage.PHI ** (np.flatnonzero(counts) + 1))))
    shift = power.solve_shift(0.79, w, sd)
    assert power.expected_auc(shift, w, sd) == pytest.approx(0.79, abs=1e-9)


def test_generated_scores_hit_requested_auc():
    rng = np.random.default_rng(2)
    gains = (0.0, 0.05, 0.15)
    base, addon = [], {g: [] for g in gains}
    for _ in range(150):
        y, a, b = power.simulate(1772, 6, rng, 0.79, gains)
        known = np.isfinite(y)
        base.append(evaluate._auc(y[known] > 0.5, a[known]))
        for g in gains:
            addon[g].append(evaluate._auc(y[known] > 0.5, b[g][known]))
    assert np.mean(base) == pytest.approx(0.79, abs=0.015)
    for g in gains:
        assert np.mean(addon[g]) == pytest.approx(0.79 + g, abs=0.015)


def test_run_power_is_seeded_and_monotone_in_gain():
    kw = {"designs": [(3, 500)], "gains": (0.0, 0.05, 0.15), "n_trials": 6, "seed": 5}
    t1, t2 = power.run_power(**kw), power.run_power(**kw)
    pd.testing.assert_frame_equal(t1, t2)
    assert list(t1.index) == [(3, 500, 0.0), (3, 500, 0.05), (3, 500, 0.15)]
    assert not t1.equals(power.run_power(**(kw | {"seed": 6})))
    # common random numbers: each trial's lower end rises with the gain, so power cannot fall
    assert t1["power"].is_monotonic_increasing


def test_power_non_decreasing_over_grid():
    table = power.run_power(designs=[(4, 700)], gains=(0.0, 0.1, 0.2), n_trials=12, seed=1)
    p = table["power"].to_numpy()
    assert np.all(np.diff(p) >= 0) and p[-1] > p[0]


def test_reading_and_cli(capsys):
    power.main(["--trials", "2", "--designs", "3:400", "--gains", "0", "0.1"])
    out = capsys.readouterr().out
    assert out.startswith(power.LABEL)
    assert "SYNTHETIC ONLY" in out
    assert "With 3 onsets (400 days), a gain of 0.10 is detected" in out
    assert "false positives at gain 0" in out
