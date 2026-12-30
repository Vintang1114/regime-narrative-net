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


# --------------------------------------------------------------------------- idea 71: newer research lines


def _rng(key, value, lo, hi):
    return {key: value, f"{key}_lo": lo, f"{key}_hi": hi}


def _log_core(con):
    """Synthetic walk-forward, boosting and incremental runs for the core section."""
    base = {"end": rt.DEFAULT_END.isoformat(), "label_fingerprint": rt.labels.FROZEN_SPEC.fingerprint(),
            "walk_forward": rt.asdict(rt.evaluate.WalkForwardConfig())}
    for i, name in enumerate(rt.evaluate.REPORTED):
        gain = -0.1 * i
        rt.db.finish_run(con, rt.db.start_run(con, "walk_forward", {**base, "model": name}), {
            "n_test_days": 2000, "n_scored_days": 1700, "n_events": 6, "event_recall": 0.5 + 0.1 * i,
            "alert_rate": 0.3, **_rng("auc", 0.8 + gain, 0.7 + gain, 0.9 + gain),
            **_rng("auc_gain", gain, gain - 0.05, gain + 0.05)})
    rt.db.finish_run(con, rt.db.start_run(con, rt.boosting.RUN_KIND, {**base, "idea": rt.boosting.IDEA_ID}), {
        **_rng("auc", 0.7, 0.6, 0.8), **_rng("auc_gain", -0.08, -0.2, 0.1),
        "events": {"event_recall": 4 / 6, "n_events": 6, "alert_rate": 0.06},
        "chance": [{"model": "boosting", "event_recall": 0.67, "event_recall_placebo": 0.2,
                    "event_recall_p": 0.029, "precision": 0.31, "precision_placebo": 0.061,
                    "precision_p": 0.0005}]})
    rt.db.finish_run(con, rt.db.start_run(con, "incremental_auc", {**base, "idea": rt.incremental.IDEA_ID}), {
        **_rng("auc_A", 0.7, 0.55, 0.83), **_rng("auc_B", 0.64, 0.48, 0.79),
        **_rng("auc_diff", -0.06, -0.15, 0.02)})


def _log_newer(con):
    """Synthetic runs of every newer kind: a null, a worse result and a better one."""
    end = {"end": rt.DEFAULT_END.isoformat()}
    rt.db.finish_run(con, rt.db.start_run(con, rt.crossasset.RUN_KIND, end), {
        "n_days": 1800, **_rng("auc_A", 0.6, 0.5, 0.7), **_rng("auc_B", 0.61, 0.5, 0.72),
        **_rng("auc_diff", 0.01, -0.03, 0.05)})
    rt.db.finish_run(con, rt.db.start_run(con, rt.markets.RUN_KIND, end), {"markets": {"QQQ": {
        "n_onsets": 3, "models": {"vol_spike_20d": _rng("auc", 0.7, 0.6, 0.8),
                                  "hankel_dmd_shift": _rng("auc_gain", -0.2, -0.3, -0.1)},
        "verdict_auc_gain": {"hankel_dmd_shift": "wrong direction"}}}})
    for name, gain in [("vol_spike_20d", 0.0), ("hankel_dmd_shift", -0.15)]:
        rt.db.finish_run(con, rt.db.start_run(con, rt.extended.KIND, {**end, "model": name}), {
            "n_events": 9, **_rng("auc", 0.7, 0.6, 0.8),
            **_rng("auc_gain", gain, gain - 0.1, gain + (0.14 if gain else 0.1))})
    rt.db.finish_run(con, rt.db.start_run(con, rt.boosting.RUN_KIND, end), {
        **_rng("auc", 0.8, 0.7, 0.9), **_rng("auc_gain", 0.2, 0.1, 0.3), "events": {}})
    rt.db.finish_run(con, rt.db.start_run(con, rt.spells.KIND, end), {
        "label": "EXPLORATORY: made-up label", "summary": {"vol_spike_20d": {
            "n_spells": 7, "median_spell_days": 4.0, "share_followed": 0.5, "n_caught": 3, "n_new": 1,
            "n_running": 2}}})


# The core section as scripts/results_table.py wrote it before idea 71, for the runs in _log_core.
CORE = (
    '## Results so far\n'
    '\n'
    'Out of sample, data to 2025-12-31, purged walk-forward, frozen labels. 2000 test days, of '
    'which 1700 calm days are scored; only 6 regime-shift onsets, so every number is noisy. '
    'Brackets are 95% ranges (block resampling).\n'
    '\n'
    '**The simple volatility rule (`vol_spike_20d`) has a higher AUC than every DMD model and '
    'than boosting.** AUC 0.5 is a coin flip.\n'
    '\n'
    '| Model | AUC | AUC minus `vol_spike_20d` | Shifts caught | Days on alert |\n'
    '|---|---|---|---|---|\n'
    '| `vol_spike_20d` | 0.800 [0.700, 0.900] | baseline | 3 of 6 | 30% |\n'
    '| `vol_spike_persist3` | 0.700 [0.600, 0.800] | -0.100 [-0.150, -0.050] | 4 of 6 | 30% |\n'
    '| `hankel_dmd_shift` | 0.600 [0.500, 0.700] | -0.200 [-0.250, -0.150] | 4 of 6 | 30% |\n'
    '| `dmd_recon_error` | 0.500 [0.400, 0.600] | -0.300 [-0.350, -0.250] | 5 of 6 | 30% |\n'
    '| `boosting` | 0.700 [0.600, 0.800] | -0.080 [-0.200, +0.100] | 4 of 6 | 6% |\n'
    '\n'
    'A difference whose range includes 0 is not a clear gap. Range wholly below 0: '
    '`vol_spike_persist3`, `hankel_dmd_shift`, `dmd_recon_error`.\n'
    '\n'
    '**Does DMD add anything on top of volatility?** Logistic regression on the volatility '
    'score alone: AUC 0.700 [0.550, 0.830]. With the DMD shift score added: 0.640 [0.480, '
    '0.790]. Difference: -0.060 [-0.150, +0.020]. No evidence that DMD adds AUC.\n'
    '\n'
    "**Better than chance?** Each model's alerts are shifted in time at random, which keeps "
    'how often and how long it alerts. p is one-sided and not adjusted for the number of '
    'models. Only the models below have a logged chance check.\n'
    '\n'
    '| Model | Shifts caught: real / random (p) | Alert-day precision: real / random (p) |\n'
    '|---|---|---|\n'
    '| `boosting` | 67% / 20% (p=0.029) | 31.0% / 6.1% (p<0.001) |\n'
    '\n'
    '**News and narrative: no results yet.** They stay locked until the planned look in the '
    '[test plan](docs/TEST_PLAN.md).'
)


def test_core_section_is_unchanged_and_comes_first():
    con = rt.db.connect()
    _log_core(con)
    assert rt.core_section(con) == CORE
    assert rt.build_section(con).startswith(CORE + "\n\n**Newer research.**")


def test_missing_runs_print_not_run():
    section = rt.logged_section({})
    for kind, _, heading in rt.logged_runs.SECTIONS:
        assert (f"- *{heading}* not run." in section) == (kind != "boosting")
    con = rt.db.connect()
    _log_core(con)  # logs a boosting run, nothing else newer
    section = rt.build_section(con).split("**Newer research.**")[1]
    # boosting is in the core table only, so the newer block neither repeats it nor says "not run"
    assert section.count(" not run.") == len(rt.logged_runs.SECTIONS) - 1
    assert "Gradient boosting changed out-of-sample AUC" not in section


def test_newer_runs_render_with_their_labels_nulls_and_worse_results():
    con = rt.db.connect()
    _log_newer(con)
    section = rt.logged_section(rt.logged_runs.load(con))
    assert "not run" not in section
    for idea in (rt.crossasset.IDEA_ID, rt.markets.IDEA_ID, rt.extended.IDEA_ID):
        assert f"Exploratory, pre-declared in `docs/HOLDOUT_LOG.md` (idea `{idea}`)." in section, idea
    assert "EXPLORATORY: made-up label. Run " in section
    assert "Adding the cross-asset features changed out-of-sample AUC against the volatility spike " \
           "alone by +0.010 (95% range −0.030 to +0.050): there is no clear evidence of a " \
           "difference." in section
    assert "On QQQ (3 shifts scored, too few to judge shifts caught" in section
    assert "DMD shift score −0.200 (wrong direction)" in section
    assert "DMD shift score, on the longer history, changed out-of-sample AUC" in section
    assert "so it ranked warnings worse" in section
    assert "Gradient boosting changed" not in section  # in the core table only
    assert "Volatility spike raised 7 alert spells (median 4 days), 50% of those judged" in section
    assert "Descriptive only" in section


def test_runs_after_the_holdout_are_not_shown():
    con = rt.db.connect()
    rt.db.finish_run(con, rt.db.start_run(con, rt.crossasset.RUN_KIND, {"end": "2026-06-30"}),
                     {"auc_diff": 0.5})
    assert "- *Do cross-asset features add warning value?* not run." in \
        rt.logged_section(rt.logged_runs.load(con))
