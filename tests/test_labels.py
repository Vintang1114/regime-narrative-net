import numpy as np
import pandas as pd
import pytest

from regime_net import labels
from regime_net.labels import FROZEN_SPEC, LabelSpec


def test_label_spec_is_frozen():
    """Thresholds are fixed by convention before modeling; changing them must be deliberate."""
    assert FROZEN_SPEC.drawdown_threshold == -0.10
    assert FROZEN_SPEC.vol_threshold == 0.30
    assert FROZEN_SPEC.fingerprint() == "824ee5a96cff8b0e"
    with pytest.raises(AttributeError):
        FROZEN_SPEC.vol_threshold = 0.25  # type: ignore[misc]


def test_fingerprint_changes_with_any_threshold():
    assert LabelSpec(vol_threshold=0.25).fingerprint() != FROZEN_SPEC.fingerprint()


def test_drawdown_and_vol_definitions():
    r = pd.Series([0.0, np.log(0.95), np.log(0.90 / 0.95), np.log(1.0 / 0.90)])
    dd = labels.trailing_drawdown(r, lookback=252)
    np.testing.assert_allclose(dd.to_numpy(), [0.0, -0.05, -0.10, 0.0], atol=1e-12)
    rv = labels.realized_vol(pd.Series(np.tile([0.01, -0.01], 20)), window=21)
    assert rv.iloc[:20].isna().all()
    assert rv.iloc[-1] == pytest.approx(0.01 * np.sqrt(252), rel=0.05)


def test_planted_crash_is_labelled(synthetic_returns):
    rets = synthetic_returns()
    lab = labels.build_labels(rets["SPY"])
    assert not lab["stress"].iloc[100:490].any()          # calm stretch stays calm
    assert lab["stress"].iloc[500:540].any()
    onset_pos = np.flatnonzero(lab["onset"].to_numpy())
    assert len(onset_pos) >= 1 and 500 <= onset_pos[0] < 540
    # Calm days in the 20 days before the onset are positive targets.
    first = onset_pos[0]
    assert (lab["target"].iloc[first - 20:first].dropna() == 1.0).all()
    assert lab["target"].iloc[first - 60:first - 21].dropna().eq(0.0).all()


def test_onset_cooldown_merges_flicker():
    stress = pd.Series([False] * 30 + [True, False, True, False, False, True] + [False] * 30)
    onsets = labels.stress_onsets(stress, cooldown=21)
    assert onsets.sum() == 1 and onsets.iloc[30]


def test_target_unknown_at_end_and_on_stress_days(synthetic_returns):
    lab = labels.build_labels(synthetic_returns()["SPY"])
    assert lab["target"].iloc[-FROZEN_SPEC.horizon:].isna().all()
    assert lab.loc[lab["stress"], "target"].isna().all()
    assert lab["target"].iloc[: FROZEN_SPEC.vol_window - 1].isna().all()


@pytest.mark.parametrize("cut", [300, 480, 520])
def test_future_data_never_alters_past_labels(synthetic_returns, cut):
    rets = synthetic_returns()["SPY"]
    shocked = rets.copy()
    shocked.iloc[cut:] = np.random.default_rng(99).normal(-0.02, 0.05, len(rets) - cut)
    a, b = labels.build_labels(rets), labels.build_labels(shocked)

    # Point-in-time columns are identical up to (but excluding) the change.
    pd.testing.assert_frame_equal(a.iloc[:cut].drop(columns="target"),
                                  b.iloc[:cut].drop(columns="target"))
    # Targets look `horizon` ahead, so they are identical only up to cut - horizon.
    h = FROZEN_SPEC.horizon
    pd.testing.assert_series_equal(a["target"].iloc[: cut - h], b["target"].iloc[: cut - h])
