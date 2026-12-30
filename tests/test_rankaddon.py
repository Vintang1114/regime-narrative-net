"""rankaddon: fit-free rank average of vol_spike_20d with an add-on percentile (post-hoc).

Offline, synthetic data only.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import crossasset, db, evaluate, holdout, incremental, rankaddon
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _cross(rets: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = rets[["SPY", "TLT"]].copy()
    for sym in ("HYG", "LQD", "UUP"):
        out[sym] = rng.normal(0, 0.004, len(out)) + (0.3 * rets["SPY"] if sym == "HYG" else 0.0)
    return out


def test_declared_in_holdout_log_before_use():
    text = holdout.HOLDOUT_LOG.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith(f"| {rankaddon.IDEA_ID} |"))
    assert "| 2026-12-30 |" in row and "POST-HOC" in row and "No other variant" in row
    assert "gate failed" in row and "wholly below 0" in row
    assert text.index("## Post-hoc tests") < text.index(f"| {rankaddon.IDEA_ID} |")
    assert holdout.data_start_for(rankaddon.IDEA_ID) == date(2015, 1, 1)
    # Post-hoc ids never get a holdout look and do not change K.
    assert rankaddon.IDEA_ID not in holdout.logged_ideas()
    assert rankaddon.RUN_KIND == "rank-addon" and rankaddon.LABEL == "post-hoc"


def test_percentile_hand_computation_and_ties():
    s = pd.Series([3.0, 1.0, 2.0, 2.0, np.nan, 5.0, 4.0, 4.0])
    p = rankaddon.causal_percentile(s, window=3)
    assert p.iloc[:2].isna().all()
    assert p.iloc[2] == pytest.approx(2 / 3)           # 2 among (3, 1, 2): rank 2
    assert p.iloc[3] == pytest.approx(2.5 / 3)         # 2 among (1, 2, 2): tie, mid-rank 2.5
    assert p.iloc[4:7].isna().all()                    # a NaN in the window
    assert p.iloc[7] == pytest.approx(1.5 / 3)         # 4 among (5, 4, 4): tie, mid-rank 1.5


def test_percentile_is_causal():
    rng = np.random.default_rng(3)
    s = pd.Series(rng.normal(size=600))
    base = rankaddon.causal_percentile(s, 252)
    for cut in (300, 450):
        changed = s.copy()
        changed.iloc[cut:] = rng.normal(5, 3, len(s) - cut)
        after = rankaddon.causal_percentile(changed, 252)
        pd.testing.assert_series_equal(after.iloc[:cut], base.iloc[:cut])


def test_percentile_invariant_to_monotone_transform():
    rng = np.random.default_rng(4)
    s = pd.Series(rng.normal(size=500))
    pd.testing.assert_series_equal(rankaddon.causal_percentile(np.exp(3 * s) + 1),
                                   rankaddon.causal_percentile(s))


def _signal(n: int, seed: int, strength: float = 1.0):
    rng = np.random.default_rng(seed)
    idx = pd.RangeIndex(n)
    raw = pd.Series(rng.normal(size=n), index=idx)
    y = pd.Series((strength * raw + rng.normal(size=n) > 1.5).astype(float), index=idx)
    return raw, y


def test_a_on_monotone_transform_equals_raw_auc():
    raw, y = _signal(800, 0)
    res = rankaddon.rank_compare(y, raw, np.exp(raw), np.exp(raw))
    assert res["gate_passed"] and res["gate_gap"] == 0.0
    assert res["auc_A"] == pytest.approx(res["auc_raw"]) and res["auc_diff"] == pytest.approx(0.0)


def test_gate_fails_when_a_drifts_from_raw():
    raw, y = _signal(800, 1)
    res = rankaddon.rank_compare(y, raw, -raw, raw)
    assert not res["gate_passed"] and res["verdict"] == "gate failed"
    assert "auc_diff" not in res and "auc_B" not in res


def test_gate_tolerance_boundary():
    raw, y = _signal(800, 2)
    noisy = raw + np.random.default_rng(9).normal(0, 0.05, len(raw))
    gap = rankaddon.rank_compare(y, raw, noisy, noisy)["gate_gap"]
    assert rankaddon.rank_compare(y, raw, noisy, noisy, tol=gap + 1e-12)["gate_passed"]
    assert not rankaddon.rank_compare(y, raw, noisy, noisy, tol=gap / 2)["gate_passed"] or gap == 0


def test_pure_noise_addon_range_includes_zero_on_average():
    """With no signal anywhere, adding a pure-noise percentile gives a B - A range around 0."""
    includes, diffs = [], []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        n = 1200
        idx = pd.RangeIndex(n)
        raw = pd.Series(rng.normal(size=n), index=idx)
        # Positives come in runs (like the labels), independent of both scores.
        y = pd.Series((np.repeat(rng.random(n // 20), 20) > 0.85).astype(float), index=idx)
        a = rankaddon.causal_percentile(raw, 252)
        noise = rankaddon.causal_percentile(pd.Series(rng.normal(size=n), index=idx), 252)
        res = rankaddon.rank_compare(y, raw, a, (a + noise) / 2, tol=1.0)
        includes.append(res["auc_diff_lo"] <= 0 <= res["auc_diff_hi"])
        diffs.append(res["auc_diff"])
    assert np.mean(includes) >= 0.8
    assert abs(np.mean(diffs)) < 0.03


def test_informative_addon_reads_success():
    rng = np.random.default_rng(5)
    n = 1500
    idx = pd.RangeIndex(n)
    raw, extra = (pd.Series(rng.normal(size=n), index=idx) for _ in range(2))
    y = pd.Series((raw + extra + 0.5 * rng.normal(size=n) > 1.5).astype(float), index=idx)
    res = rankaddon.rank_compare(y, raw, raw, (raw.rank() + extra.rank()) / 2, tol=1.0)
    assert res["verdict"] == "success" and res["auc_diff_lo"] > 0
    assert rankaddon.reading(-0.2, -0.1) == "worse" and rankaddon.reading(-0.1, 0.1) == "inconclusive"


def test_orientation_follows_declared_signs(synthetic_returns):
    rets = synthetic_returns(n=700, crash_at=500)
    cross = _cross(rets)
    s = rankaddon.oriented_scores(rets, cross, CFG)
    plain = crossasset.cross_asset_features(cross).reindex(s.index)
    pd.testing.assert_series_equal(s["credit_gap_20d"], -plain["credit_gap_20d"], check_names=False,
                                   check_freq=False)
    pd.testing.assert_series_equal(s["dollar_20d"], plain["dollar_20d"], check_names=False, check_freq=False)
    vol = evaluate.model_scores(rets, CFG)["hankel_dmd_shift"]
    pd.testing.assert_series_equal(s["hankel_dmd_shift"], vol, check_names=False, check_freq=False)


def test_run_uses_exactly_the_incremental_rows(synthetic_returns):
    rets = synthetic_returns(n=1000, crash_at=600)
    res = rankaddon.run_rankaddon(rets, _cross(rets), CFG)
    inc = incremental.run_incremental(rets, CFG)
    assert res["n_incremental_rows"] == inc["n_days"] and res["n_incremental_pos"] == inc["n_pos"]
    hankel = res["comparisons"]["hankel_dmd_shift"]
    assert hankel["n_rows_given"] == inc["n_days"] and hankel["n_dropped"] == 0
    assert set(res["comparisons"]) == {"hankel_dmd_shift", "cross_asset"}
    for c in res["comparisons"].values():
        assert c["verdict"] in {"success", "worse", "inconclusive", "gate failed"}
    with pytest.raises(ValueError, match="holdout"):
        rankaddon.run_rankaddon(rets, _cross(rets), CFG, end=date(2026, 3, 1))


def test_cli_logs_one_post_hoc_run(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    cross = _cross(rets)
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setattr(rankaddon.db, "load_log_returns",
                        lambda con, universe, **_: cross if "HYG" in universe else rets)
    monkeypatch.setattr(rankaddon, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    rankaddon.main(["--db", str(path), "--min-train", "300", "--step", "60",
                    "--window", "40", "--delays", "3", "--test-start", "2020-06-01"])
    out = capsys.readouterr().out
    assert "post-hoc" in out and "gate:" in out and "Add-on cross_asset" in out
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status, config_json FROM runs")
    finally:
        con.close()
    assert row[:2] == ("rank-addon", "ok") and '"label": "post-hoc"' in row[2]
