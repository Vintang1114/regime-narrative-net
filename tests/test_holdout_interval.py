"""holdout_interval: the studentized block range used by holdout looks only. Offline, synthetic data."""

import numpy as np
import pandas as pd
import pytest

from regime_net import coverage, evaluate, uncertainty


def _data(n=250, seed=0, ties=False):
    y, a, b = coverage.simulate(n, np.random.default_rng(seed))
    if ties:
        a, b = np.round(a, 1), np.round(b, 1)
    return y, a, b


@pytest.mark.parametrize("ties", [False, True])
def test_auc_parts_matches_evaluate_auc(ties):
    y, a, _ = _data(ties=ties)
    known, yy = np.isfinite(y), y > 0.5
    auc, psi = uncertainty.auc_parts(np.ones((1, len(y))), y, a)
    assert auc[0] == pytest.approx(evaluate._auc(yy[known], a[known]))
    idx = uncertainty.block_indices(len(y), n_resamples=50)
    auc, psi = uncertainty.auc_parts(uncertainty.resample_counts(idx, len(y)), y, a)
    ref = [evaluate._auc(yy[r[known[r]]], a[r[known[r]]]) for r in idx]
    np.testing.assert_allclose(auc, ref, equal_nan=True)
    counts = uncertainty.resample_counts(idx, len(y))
    ok = np.isfinite(auc)
    np.testing.assert_allclose((counts * psi).sum(axis=1)[ok], 0, atol=1e-12)   # shares sum to zero
    assert (psi[:, ~known] == 0).all()


def test_holdout_interval_is_deterministic_and_nested():
    y, a, b = _data()
    d = evaluate._auc((y > 0.5)[np.isfinite(y)], a[np.isfinite(y)]) - evaluate._auc(
        (y > 0.5)[np.isfinite(y)], b[np.isfinite(y)])
    lo, hi = uncertainty.holdout_interval(y, a, b)
    assert (lo, hi) == uncertainty.holdout_interval(y, a, b)
    clo, chi = uncertainty.holdout_interval(y, a, b, 1 - 0.05 / 6)
    assert clo < lo < d < hi < chi


def test_holdout_interval_undefined():
    y, a, b = _data()
    assert np.isnan(uncertainty.holdout_interval(np.zeros(250), a, b)).all()      # one class
    assert np.isnan(uncertainty.holdout_interval(y, a, a)).all()                  # no difference at all
    assert np.isnan(uncertainty.holdout_interval([], [], [])).all()


def test_development_ranges_unchanged(monkeypatch):
    """add_ranges keeps the 60-day percentile block range; it never calls holdout_interval."""
    def boom(*_a, **_k):
        raise AssertionError("development ranges must not use holdout_interval")

    monkeypatch.setattr(uncertainty, "holdout_interval", boom)
    y, a, b = _data(n=1800, seed=4)
    idx_days = pd.bdate_range("2015-01-01", periods=len(y))
    preds = {name: pd.DataFrame({"score": s, "y": y, "alert": s > 1}, index=idx_days)
             for name, s in (("base", b), ("model", a))}
    metrics = {name: evaluate.score_predictions(p, pd.Series(False, index=idx_days), 20)
               for name, p in preds.items()}
    evaluate.add_ranges(preds, metrics)
    known, yy = np.isfinite(y), y > 0.5

    def gain(rows):
        rows = rows[known[rows]]
        return evaluate._auc(yy[rows], a[rows]) - evaluate._auc(yy[rows], b[rows])

    expected = uncertainty.interval(gain, uncertainty.block_indices(len(y), 60, 2000, 0))
    assert (metrics["model"]["auc_gain_lo"], metrics["model"]["auc_gain_hi"]) == pytest.approx(expected)


def test_coverage_smoke_runs_the_adopted_method():
    names = [coverage.ADOPTED, "pct_block60", "shift_test"]
    t1 = coverage.run_candidates(n=250, n_trials=4, seed=1, names=names)
    t2 = coverage.run_candidates(n=250, n_trials=4, seed=1, names=names)
    pd.testing.assert_frame_equal(t1, t2)
    assert set(t1.index.get_level_values("method")) == set(names)
    assert t1.loc[(coverage.ADOPTED, "corrected K=6"), "nominal_miss"] == pytest.approx(0.05 / 6)
    y, a, b = _data(seed=2)
    assert coverage.candidates(250)[coverage.ADOPTED](y, a, b, 0.95) == uncertainty.holdout_interval(y, a, b)
    assert coverage.ADOPTED == f"t_block{uncertainty.BLOCK_DAYS}"


def test_qualifies():
    idx = pd.MultiIndex.from_product([["good", "bad"], ["95%", "K"]], names=["method", "level"])
    table = pd.DataFrame({"nominal_miss": [0.05, 0.01] * 2, "miss": [0.055, 0.012, 0.07, 0.01]}, index=idx)
    assert coverage.qualifies(table) == ["good"]


def test_cli_candidates_small_run(capsys):
    coverage.main(["--candidates", "--sizes", "120", "--trials", "1"])
    out = capsys.readouterr().out
    assert out.startswith("SYNTHETIC ONLY") and "Adopted for holdout looks: t_block60" in out


def test_reading_rule_records_the_choice_before_any_look():
    from regime_net import holdout

    text = holdout.HOLDOUT_LOG.read_text()
    rule = text.split("## Reading rule", 1)[1].split("### Per idea", 1)[0]
    assert "holdout_interval" in rule and "weak evidence" not in rule.split("withdrawn", 1)[1]
    assert "Amendment 2026-12-30" in rule and "500" in rule and "inconclusive" in rule
    assert "ONE method and its pass mark fixed before its coverage run" in rule
    assert "24.7%" in rule and "13.7%" in rule                    # the old method's numbers stay
    assert holdout.first_look_date() is None
