import numpy as np
import pandas as pd
import pytest

from regime_net import evaluate
from regime_net import volatility as v

CFG = v.VolConfig(min_train=200, min_train_feature=60, step=40)


def test_future_variance_hand_example():
    r = pd.Series([0.0, 0.01, 0.03, 0.02])
    out = np.exp(v.future_log_variance(r, 2))
    assert out[0] == pytest.approx((0.01**2 + 0.03**2) / 2)
    assert out[1] == pytest.approx((0.03**2 + 0.02**2) / 2)
    assert out[2:].isna().all()


def test_forecasts_never_use_later_data(synthetic_returns):
    r = synthetic_returns()["SPY"]
    r2 = r.copy()
    r2.iloc[600:] *= 7
    x = pd.Series(np.random.default_rng(1).normal(size=len(r)), index=r.index)
    out = []
    for ret in (r, r2):
        har, actual = v.har_forecast(ret, CFG), v.future_log_variance(ret, CFG.horizon)
        out.append((har, v.add_feature(har, actual, x, CFG)))
    end = r.index[599]
    for a, b in zip(*out, strict=True):
        assert len(a.loc[:end]) > 50
        pd.testing.assert_series_equal(a.loc[:end], b.loc[:end])


def _errors(n=1500):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=n)
    x = pd.Series(rng.normal(size=n), index=idx)
    return pd.Series(0.0, index=idx), pd.Series(0.8 * x + rng.normal(0, 0.5, n), index=idx), x


def test_real_signal_is_found_and_noise_is_not():
    base, actual, x = _errors()
    noise = pd.Series(np.random.default_rng(9).normal(size=len(x)), index=x.index)
    good = v.signal_test(base, actual, x)
    assert good["corr_lo"] > 0.5
    bad = v.signal_test(base, actual, noise)
    assert bad["corr_lo"] < 0 < bad["corr_hi"]
    res = v.compare(actual, {v.BASELINE: base, "good": v.add_feature(base, actual, x, CFG)}, CFG)
    assert res["good"]["gain_pct_lo"] > 0 and res[v.BASELINE]["gain_pct"] == 0


def test_constant_shift_in_errors_is_not_credited_to_a_signal():
    base, _, x = _errors()
    pd.testing.assert_series_equal(v.add_feature(base, base + 1.0, x, CFG), base.loc[
        v.add_feature(base, base + 1.0, x, CFG).index], check_names=False, atol=1e-9)


def test_run_evaluation_logs_every_model(con, synthetic_returns):
    walk = evaluate.WalkForwardConfig(min_train=250, step=60, dmd_window=40, dmd_delays=3,
                                      score_lookback=120, score_min_periods=40)
    res = v.run_evaluation(con, synthetic_returns(n=1000), walk)
    assert v.BASELINE in res and len({m["n_days"] for m in res.values()}) == 1
    n = con.execute("SELECT count(*) FROM runs WHERE kind='vol_forecast' AND status='ok'").fetchone()[0]
    assert n == len(res) == 4
