"""markets: the warning models with other target markets. Offline, synthetic data only."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, holdout, labels, markets
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _rets(synthetic_returns, start="2019-01-01"):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range(start, periods=len(rets), name="ts")
    return rets


def test_model_scores_spy_default_unchanged(synthetic_returns):
    rets = _rets(synthetic_returns)
    a, b = evaluate.model_scores(rets, CFG), evaluate.model_scores(rets, CFG, "SPY")
    assert list(a) == list(evaluate.MODELS)
    for k in a:
        pd.testing.assert_series_equal(a[k], b[k])


def test_spy_target_matches_run_evaluation(synthetic_returns, con):
    """With SPY as the target, markets reproduces evaluate's SPY numbers exactly."""
    rets = _rets(synthetic_returns)
    db.init_schema(con)
    ref = evaluate.run_evaluation(con, rets, CFG)
    res = markets.run_market(rets, "SPY", CFG)
    for name in evaluate.MODELS:
        got, want = res["models"][name], ref[name]
        for k, v in got.items():
            nan = isinstance(v, float) and np.isnan(v)
            assert np.isnan(want[k]) if nan else v == want[k], k
    want_chance = ref[evaluate.PERSIST_BASE]["chance"].loc[list(evaluate.MODELS)]
    pd.testing.assert_frame_equal(res["chance"], want_chance)


def test_target_market_drives_labels_and_vol_spike_only(synthetic_returns):
    rets = _rets(synthetic_returns)
    res = markets.run_market(rets, "QQQ", CFG)
    spy = markets.run_market(rets, "SPY", CFG)
    lab = labels.build_labels(rets["QQQ"], labels.FROZEN_SPEC)
    p = res["preds"]["vol_spike_20d"]
    pd.testing.assert_series_equal(p["y"], lab["target"].reindex(p.index), check_names=False)
    vs = evaluate.vol_spike_score(rets["QQQ"], CFG.vol_window, CFG.score_lookback, CFG.score_min_periods)
    assert np.allclose(p["score"], vs.reindex(p.index))
    # DMD runs on the full universe, so its score path is the same whatever the target.
    pd.testing.assert_series_equal(res["preds"]["hankel_dmd_shift"]["score"],
                                   spy["preds"]["hankel_dmd_shift"]["score"])
    assert set(res["models"]) == set(evaluate.MODELS)
    for name in markets.DMD_MODELS:
        m = res["models"][name]
        assert m["auc_gain"] == pytest.approx(m["auc"] - res["models"]["vol_spike_20d"]["auc"])
        assert m["auc_gain_lo"] <= m["auc_gain_hi"]
    assert list(res["chance"].index) == list(evaluate.MODELS)


def test_frozen_spec_untouched():
    assert labels.FROZEN_SPEC == labels.LabelSpec() and labels.FROZEN_SPEC.reference_symbol == "SPY"
    assert markets.MARKETS == ("QQQ", "IWM", "EEM", "TLT", "HYG", "GLD")


def test_no_lookahead(synthetic_returns):
    """Scrambling every return after a cut never changes predictions up to that cut."""
    rets = _rets(synthetic_returns)
    res = markets.run_market(rets, "TLT", CFG)
    p = res["preds"]["hankel_dmd_shift"]
    cut = p.index[p["fold"] == 2][-1]
    r2 = rets.copy()
    later = r2.index > cut
    r2.loc[later] = np.random.default_rng(5).normal(0, 0.05, size=(later.sum(), r2.shape[1]))
    res2 = markets.run_market(r2, "TLT", CFG)
    for name in evaluate.MODELS:
        a, b = res["preds"][name], res2["preds"][name]
        cols = ["score", "threshold", "alert", "fold"]
        pd.testing.assert_frame_equal(a.loc[a.index <= cut, cols], b.loc[b.index <= cut, cols])


def test_stops_at_default_end_and_skips_missing(synthetic_returns):
    rets = _rets(synthetic_returns, start="2022-06-01")   # runs into 2026
    out = markets.run_markets(rets, ("QQQ", "IWM", "GLD"), CFG)
    assert list(out) == ["QQQ", "GLD"]
    for r in out.values():
        assert r["preds"]["vol_spike_20d"].index.max() <= pd.Timestamp(holdout.DEFAULT_END)
    with pytest.raises(ValueError, match="holdout"):
        markets.run_market(rets, "QQQ", CFG, end=date(2026, 3, 1))


def test_cli_logs_one_markets_run(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = _rets(synthetic_returns)
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setattr(markets.db, "load_log_returns", lambda con, universe, **_: rets)
    monkeypatch.setattr(markets, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    markets.main(["--db", str(path), "--min-train", "300", "--step", "60",
                  "--window", "40", "--delays", "3", "--test-start", "2020-06-01"])
    out = capsys.readouterr().out
    assert "== QQQ ==" in out and "== GLD ==" in out and "auc_gain verdict" in out
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status, metrics_json FROM runs")
    finally:
        con.close()
    assert row[:2] == ("markets", "ok")
    assert '"QQQ"' in row[2] and '"IWM"' not in row[2]


def test_idea_is_declared_in_holdout_log():
    row = holdout.logged_ideas()[markets.IDEA_ID]
    assert "2025-12-31" in row["rules"] and not row["holdout look date"] and not row["result"]
    assert "auc_gain" in holdout.reading_rules()[markets.IDEA_ID]
