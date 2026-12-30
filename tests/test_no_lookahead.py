"""Property test: replacing every return after day k with noise never changes anything known by day k.

Synthetic data only. Model scores, walk-forward thresholds and alerts must match through day k.
"""

import numpy as np
import pandas as pd
import pytest

from regime_net import evaluate, labels
from tests.conftest import make_synthetic_returns

CFG = evaluate.WalkForwardConfig(min_train=250, step=50, dmd_window=30, dmd_delays=3,
                                 score_lookback=100, score_min_periods=30)
N = 560
COLS = ["score", "threshold", "alert", "fold"]


def _pipeline(rets: pd.DataFrame):
    """Scores and out-of-sample predictions for every model."""
    scores = evaluate.model_scores(rets, CFG)
    target = labels.build_labels(rets["SPY"])["target"]
    preds = {name: evaluate.walk_forward(s, target, labels.FROZEN_SPEC.horizon, CFG.min_train,
                                         CFG.step, CFG.test_start)[0]
             for name, s in scores.items()}
    return scores, preds


@pytest.fixture(scope="module")
def base():
    rets = make_synthetic_returns(n=N, crash_at=420, crash_len=40, seed=3)
    return rets, _pipeline(rets)


def _shock(rets: pd.DataFrame, k: pd.Timestamp, seed: int) -> pd.DataFrame:
    out = rets.copy()
    after = out.index > k
    out.loc[after] = np.random.default_rng(seed).normal(-0.01, 0.04, out.loc[after].shape)
    return out


@pytest.mark.parametrize("frac", [0.05, 0.4, 0.8])
def test_noise_after_k_never_changes_scores_or_alerts_up_to_k(base, frac):
    rets, (scores, preds) = base
    oos = next(iter(preds.values())).index
    k = oos[int(frac * (len(oos) - 2))]
    s2, p2 = _pipeline(_shock(rets, k, seed=int(frac * 100)))

    for name, s in scores.items():
        pd.testing.assert_series_equal(s.loc[:k], s2[name].loc[:k])
    for name, p in preds.items():
        pd.testing.assert_frame_equal(p.loc[:k, COLS], p2[name].loc[:k, COLS])
    # The shock does reach later days, so the check above is not vacuous.
    assert any(not scores[n].loc[k:].iloc[1:].equals(s2[n].loc[k:].iloc[1:]) for n in scores)
