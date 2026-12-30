import numpy as np
import pytest

from regime_net import uncertainty as u


def test_blocks_are_consecutive_and_repeatable():
    idx = u.block_indices(100, block=10, n_resamples=5)
    assert idx.shape == (5, 100)
    assert set(np.diff(idx[:, :10], axis=1).ravel() % 100) == {1}
    np.testing.assert_array_equal(idx, u.block_indices(100, block=10, n_resamples=5))


def test_interval_contains_mean_and_widens_with_overlap():
    rng = np.random.default_rng(0)
    x = np.repeat(rng.normal(size=50), 20)          # 1000 days, only 50 independent values
    lo, hi = u.interval(lambda r: x[r].mean(), u.block_indices(1000, 60, 500))
    lo1, hi1 = u.interval(lambda r: x[r].mean(), u.block_indices(1000, 1, 500))
    assert lo < x.mean() < hi and (hi - lo) > 2 * (hi1 - lo1)


def test_interval_undefined():
    assert np.isnan(u.interval(lambda r: float("nan"), u.block_indices(10, 2, 5))).all()


def test_wilson():
    lo, hi = u.wilson(7, 7)
    assert lo == pytest.approx(0.646, abs=1e-3) and hi == pytest.approx(1.0)
    assert np.isnan(u.wilson(0, 0)).all()
