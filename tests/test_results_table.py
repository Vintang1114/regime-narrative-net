import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("results_table", ROOT / "scripts" / "results_table.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def _log(con, end, auc, holdout_look=None):
    cfg = {"model": "vol_spike_20d", "end": end, "holdout_look": holdout_look,
           "label_fingerprint": rt.labels.FROZEN_SPEC.fingerprint(),
           "walk_forward": rt.asdict(rt.evaluate.WalkForwardConfig())}
    rt.db.finish_run(con, rt.db.start_run(con, "walk_forward", cfg), {"auc": auc})


def test_only_runs_cut_at_the_holdout_are_used():
    con = rt.db.connect()
    _log(con, "2025-12-31", 0.7)
    _log(con, None, 0.1)                       # logged before runs were cut
    _log(con, "2026-06-30", 0.2, "some-idea")  # a holdout look
    assert rt.latest_run(con, "walk_forward", "model", "vol_spike_20d") == {"auc": 0.7}


def test_replace_section_keeps_the_rest_and_needs_markers():
    text = f"a\n{rt.START}\nold\n{rt.END}\nb\n"
    assert rt.replace_section(text, "new") == f"a\n{rt.START}\nnew\n{rt.END}\nb\n"
    with pytest.raises(SystemExit):
        rt.replace_section("no markers", "new")


def test_readme_module_table_lists_every_module():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in (ROOT / "src" / "regime_net").glob("*.py"):
        assert f"| `{path.name}` |" in readme, path.name
