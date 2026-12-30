"""Research findings tab: read-only sections for logged runs (idea 69)."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from regime_net import app, db, logged_runs
from regime_net.holdout import DEFAULT_END

APP = str(Path(app.__file__))
KINDS = [kind for kind, _, _ in logged_runs.SECTIONS]


@pytest.fixture
def run_app(monkeypatch, tmp_path):
    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "test.duckdb"))
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD")
    monkeypatch.setenv("EVAL_START_DATE", "")
    return lambda: AppTest.from_file(APP, default_timeout=120).run()


@pytest.fixture
def path(tmp_path, synthetic_returns):
    levels = 100 * np.exp(synthetic_returns(n=1000, crash_at=850).cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    con = db.connect(tmp_path / "test.duckdb")
    db.upsert_prices(con, prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1,
                                        source="synthetic"))
    con.close()
    return tmp_path / "test.duckdb"


def _ranged(key, value, lo, hi):
    return {key: value, f"{key}_lo": lo, f"{key}_hi": hi}


def _log(con, kind, metrics, end=DEFAULT_END, status="ok", **config):
    run_id = db.start_run(con, kind, {"end": end.isoformat(), **config})
    db.finish_run(con, run_id, metrics, status=status)


def _cross(diff):
    return {"n_days": 900, **_ranged("auc_A", 0.6, 0.5, 0.7), **_ranged("auc_B", 0.7, 0.6, 0.8),
            **_ranged("auc_diff", diff, diff - 0.01, diff + 0.01)}


def _log_all(con):
    _log(con, "crossasset", _cross(0.111))
    model = {**_ranged("auc", 0.7, 0.6, 0.8), **_ranged("auc_gain", -0.2, -0.3, -0.1)}
    _log(con, "markets", {"markets": {"QQQ": {
        "n_onsets": 3, "models": {"vol_spike_20d": _ranged("auc", 0.7, 0.6, 0.8), "hankel_dmd_shift": model},
        "verdict_auc_gain": {"hankel_dmd_shift": "wrong direction"}}}})
    for name, gain in [("vol_spike_20d", 0.0), ("hankel_dmd_shift", 0.05)]:
        _log(con, "extended", {"n_events": 9, **_ranged("auc", 0.7, 0.6, 0.8),
                               **_ranged("event_recall", 0.5, 0.3, 0.7),
                               **_ranged("auc_gain", gain, gain - 0.1, gain + 0.1)}, model=name)
    _log(con, "boosting", {**_ranged("auc", 0.8, 0.7, 0.9), **_ranged("auc_base", 0.6, 0.5, 0.7),
                           **_ranged("auc_gain", 0.2, 0.1, 0.3), "events": {}, "chance": None})
    _log(con, "spells", {"label": "EXPLORATORY: made-up label", "summary": {"vol_spike_20d": {
        "n_spells": 7, "median_spell_days": 4.0, "share_followed": None, "n_caught": 3, "n_new": 1,
        "n_running": 2}}})


def _findings(at):
    assert not at.exception
    return at.tabs[app.TABS.index("Research findings")]


def _text(tab, kind="markdown"):
    return " ".join(e.value for e in getattr(tab, kind))


def test_every_kind_says_how_to_run_it_when_missing(run_app, path):
    tab = _findings(run_app())
    assert [i.value for i in tab.info] == [f"not run yet — run `make {k}`" for k in KINDS]
    makefile = (Path(__file__).parents[1] / "Makefile").read_text()
    for kind in KINDS:
        assert f"\n{kind}:" in makefile


def test_logged_runs_show_numbers_verdicts_and_labels(run_app, path):
    con = db.connect(path)
    _log_all(con)
    con.close()
    tab = _findings(run_app())
    assert not tab.info
    text = _text(tab)
    assert "by +0.111 (95% range +0.101 to +0.121): the whole range is above zero" in text
    assert "On QQQ (3 shifts scored, too few" in text and "−0.200 (wrong direction)" in text
    assert "DMD shift score, on the longer history," in text and "no clear evidence" in text
    assert "Gradient boosting changed out-of-sample AUC" in text
    assert "Volatility spike raised 7 alert spells (median 4 days), an unknown share" in text
    captions = _text(tab, "caption")
    assert "EXPLORATORY: made-up label" in captions
    for idea in ("cross-asset", "multi-market", "extended-history", "boosting-warning"):
        assert f"(idea `{idea}`)" in captions
    tables = [d.value for d in tab.dataframe]
    assert any("Verdict" in t.index and t.loc["Verdict", "Result"] == "success" for t in tables)


def test_runs_past_the_cutoff_or_failed_are_ignored(run_app, path):
    con = db.connect(path)
    _log(con, "crossasset", _cross(0.111))
    _log(con, "crossasset", _cross(0.222), end=DEFAULT_END + timedelta(days=1))
    _log(con, "crossasset", _cross(0.333), status="failed")
    _log(con, "markets", {"markets": {}}, end=date(2026, 6, 30))
    con.close()
    tab = _findings(run_app())
    text = _text(tab)
    assert "+0.111" in text and "+0.222" not in text and "+0.333" not in text
    assert "not run yet — run `make markets`" in [i.value for i in tab.info]


def test_extended_does_not_mix_universe_rules(path):
    con = db.connect(path)
    _log(con, "extended", {"auc": 0.1}, model="dmd_recon_error", universe_rule="fixed")
    _log(con, "extended", {"auc": 0.2}, model="vol_spike_20d", universe_rule="available")
    assert list(logged_runs.load(con)["extended"]["metrics"]) == ["vol_spike_20d"]
    con.close()


@pytest.mark.parametrize(("warning", "line"), [
    (None, None),
    ("The newest backup is much smaller.", "⚠️ The newest backup is much smaller."),
])
def test_health_tab_backup_row(run_app, path, monkeypatch, warning, line):
    seen = []

    def fake(db_path, second_dir=None):
        seen.append((Path(db_path), second_dir))
        return None, 4, warning

    monkeypatch.setattr("regime_net.backup.backup_status", fake, raising=False)
    at = run_app()
    assert not at.exception
    shown = [m.value for m in at.tabs[app.TABS.index("Health")].markdown]
    if line is None:
        assert not any("smaller" in m for m in shown)
    else:
        assert line in shown
    assert seen[0][0] == path


# --------------------------------------------------------------------------- tries count (idea 81)


def test_tries_count_public_ideas_and_ok_runs_only(path):
    con = db.connect(path)
    _log(con, "crossasset", {}, idea="cross-asset")
    _log(con, "crossasset", {}, idea="cross-asset")
    _log(con, "boosting", {}, idea="boosting-warning")
    _log(con, "incremental_auc", {}, idea="incremental-dmd-over-vol")   # counted by its public idea id
    _log(con, "spells", {})                                              # public kind, no idea id
    _log(con, "boosting", {}, status="failed", idea="boosting-warning")  # not ok
    _log(con, "crossasset", {}, end=DEFAULT_END + timedelta(days=1), idea="cross-asset")   # past the cut
    _log(con, "example_private", {}, idea="example_private")             # foreign kind and idea
    _log(con, "boosting", {}, idea="example_private")                    # foreign idea on a public kind
    _log(con, "walk_forward", {}, model="vol_spike_20d")                 # not on the allow-lists
    assert logged_runs.tries(con) == {"ideas": 3, "runs": 6}
    con.close()
    assert logged_runs.tries_line({"ideas": 1, "runs": 2}) == (
        "So far 1 logged idea and 2 runs (a lower bound; ranges and p-values shown are not adjusted for "
        "this many tries).")


def test_tries_line_on_the_tab_never_names_a_foreign_kind(run_app, path):
    con = db.connect(path)
    _log_all(con)
    _log(con, "markets", {"markets": {}}, idea="multi-market")
    _log(con, "example_private", {"note": "example_private"}, idea="example_private")
    con.close()
    tab = _findings(run_app())
    text = _text(tab) + _text(tab, "caption")
    assert "So far 1 logged idea and 7 runs (a lower bound" in text
    assert "example_private" not in text
