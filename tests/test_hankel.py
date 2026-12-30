import numpy as np
import pandas as pd
import pytest

from regime_net import dmd

# --------------------------------------------------------------------------- Hankel embedding


@pytest.mark.parametrize("n,m,d", [(3, 10, 1), (3, 10, 4), (1, 7, 7), (16, 60, 5)])
def test_hankel_shapes(n, m, d):
    X = np.arange(n * m, dtype=float).reshape(n, m)
    H = dmd.hankel_embed(X, d)
    assert H.shape == (n * d, m - d + 1)


def test_hankel_block_structure():
    X = np.arange(30, dtype=float).reshape(3, 10)
    H = dmd.hankel_embed(X, 4)
    for k in range(4):
        for j in range(H.shape[1]):
            np.testing.assert_array_equal(H[3 * k:3 * (k + 1), j], X[:, j + k])
    np.testing.assert_array_equal(dmd.hankel_embed(X, 1), X)


@pytest.mark.parametrize("bad", [0, -1, 11])
def test_hankel_rejects_bad_delays(bad):
    with pytest.raises(ValueError):
        dmd.hankel_embed(np.ones((2, 10)), bad)


def test_hankel_rejects_1d():
    with pytest.raises(ValueError):
        dmd.hankel_embed(np.ones(10), 2)


def test_hankel_dmd_recovers_frequency_plain_dmd_cannot():
    theta = 0.4
    x = np.cos(theta * np.arange(200))[None, :]       # one sensor: plain DMD is rank 1
    plain = dmd.fit_dmd(x, rank=2)
    assert plain.rank == 1
    res = dmd.fit_hankel_dmd(x, delays=4, rank="gavish_donoho")
    assert res.rank == 2
    np.testing.assert_allclose(np.abs(res.eigenvalues), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.sort(np.abs(np.angle(res.eigenvalues))), [theta, theta], atol=1e-6)


def test_hankel_dmd_needs_enough_snapshots():
    with pytest.raises(ValueError):
        dmd.fit_hankel_dmd(np.ones((2, 6)), delays=5)


# --------------------------------------------------------------------------- rank selection


def _svals(M):
    return np.linalg.svd(M, compute_uv=False)


def test_rank_zero_for_zero_empty_or_nonfinite():
    assert dmd.select_rank(np.zeros(5), (5, 8)) == 0
    assert dmd.select_rank(np.array([]), (0, 0)) == 0
    assert dmd.select_rank(np.array([np.nan, 1.0]), (2, 2)) == 0
    assert dmd.fit_dmd(np.zeros((4, 10)), rank="gavish_donoho").rank == 0


@pytest.mark.parametrize("method", ["gavish_donoho", "energy"])
def test_rank_one_matrix(method):
    M = np.outer(np.arange(1, 6), np.arange(1, 9)).astype(float)
    assert dmd.select_rank(_svals(M), M.shape, method) == 1


def test_gavish_donoho_recovers_low_rank_under_noise():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(100, 3)) @ rng.normal(size=(3, 80)) * 3.0
    M = signal + 0.05 * rng.normal(size=signal.shape)
    assert dmd.select_rank(_svals(M), M.shape, "gavish_donoho") == 3


def test_pure_noise_floors_at_one():
    M = np.random.default_rng(1).normal(size=(50, 40))
    assert dmd.select_rank(_svals(M), M.shape, "gavish_donoho") >= 1


def test_rank_caps_and_energy_bounds():
    M = np.random.default_rng(2).normal(size=(10, 12))
    s = _svals(M)
    assert dmd.select_rank(s, M.shape, "energy", energy=1.0) == 10   # full numerical rank
    assert dmd.select_rank(s, M.shape, "energy", energy=1.0, max_rank=3) == 3
    assert dmd.fit_dmd(M, rank=50).rank <= 10                        # int rank capped
    with pytest.raises(ValueError):
        dmd.select_rank(s, M.shape, "energy", energy=0.0)
    with pytest.raises(ValueError):
        dmd.select_rank(s, M.shape, "nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dmd.select_rank(s, M.shape, max_rank=0)


def test_square_matrix_gavish_donoho():
    M = np.diag([10.0, 5.0, 1e-3, 1e-3, 1e-3])
    assert dmd.select_rank(_svals(M), M.shape, "gavish_donoho") == 2


# --------------------------------------------------------------------------- graph spectrum & z-score


def test_correlation_spectrum_features():
    perfect = np.ones((4, 4))
    f = dmd.correlation_spectrum_features(perfect)
    assert f["absorption"] == pytest.approx(1.0) and f["corr_eig_gap"] == pytest.approx(1.0)
    f = dmd.correlation_spectrum_features(np.eye(4))
    assert f["corr_eig_gap"] == pytest.approx(0.0) and f["absorption"] == pytest.approx(0.25)


def test_causal_robust_z_flat_history():
    x = pd.Series([1.0] * 70 + [1.0, 2.0, 0.0])
    z = dmd.causal_robust_z(x, lookback=60, min_periods=60, clip=5.0)
    assert z.iloc[:60].isna().all()
    assert z.iloc[70] == 0.0 and z.iloc[71] == 5.0
    assert z.iloc[72] == pytest.approx(-5.0)


# --------------------------------------------------------------------------- causality of the full score


@pytest.mark.parametrize("cut", [250, 400])
def test_future_data_never_alters_past_shift_scores(synthetic_returns, cut):
    rets = synthetic_returns(n=450, crash_at=300)
    shocked = rets.copy()
    shocked.iloc[cut:] = np.random.default_rng(5).normal(0, 0.05, shocked.iloc[cut:].shape)

    def score(r):
        feats = dmd.baseline_features(r, window=40, delays=3)
        return feats.join(dmd.shift_score(feats, lookback=120, min_periods=40))

    a, b = score(rets), score(shocked)
    end = rets.index[cut - 1]
    pd.testing.assert_frame_equal(a.loc[:end], b.loc[:end])
    assert a.loc[:end, "shift_score"].notna().any()
    assert not a.loc[rets.index[cut]:].equals(b.loc[rets.index[cut]:])   # sanity: future did change
