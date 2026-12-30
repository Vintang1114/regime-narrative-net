"""Read-only sections for the latest logged research runs on the Research findings tab.

Everything here comes from the ``runs`` table: nothing is recomputed and no prices are read. A run is
shown only if it finished ``ok`` and its logged ``end`` is on or before :data:`holdout.DEFAULT_END`.
"""

from __future__ import annotations

import json
from typing import Any

import duckdb
import pandas as pd
import streamlit as st

from regime_net import (
    boosting,
    crossasset,
    db,
    episodes,
    evaluate,
    extended,
    holdout,
    incremental,
    markets,
    rankaddon,
    spells,
)

# (run kind, also the make target; holdout-log idea id; heading). Spells has no idea id.
SECTIONS: tuple[tuple[str, str | None, str], ...] = (
    (crossasset.RUN_KIND, crossasset.IDEA_ID, "Do cross-asset features add warning value?"),
    (markets.RUN_KIND, markets.IDEA_ID, "Do the warning models work on other markets?"),
    (extended.KIND, extended.IDEA_ID, "Does a longer history (from 2005) change the answer?"),
    (boosting.RUN_KIND, boosting.IDEA_ID, "Does gradient boosting beat the volatility spike?"),
    (spells.KIND, None, "Are the alerts fresh warnings, or alerts that stay on?"),
)
NAMES = {
    "vol_spike_20d": "Volatility spike",
    "vol_spike_persist3": f"Volatility spike, {evaluate.PERSIST_K} days in a row",
    "hankel_dmd_shift": "DMD shift score",
    "dmd_recon_error": "DMD fit error",
}
ENDED = "status = 'ok' AND json_extract_string(config_json, '$.end') <= ?"
LATEST = f"""
    SELECT config_json, metrics_json, started_at, git_sha FROM runs
    WHERE kind = ? AND {ENDED} ORDER BY started_at DESC LIMIT 1
"""
# The extended run logs one row per model; take each model's latest row with the same settings.
SAME_SETTINGS = ("$.universe_rule", "$.start", "$.end", "$.first_data_date")
LATEST_MODEL = f"""
    SELECT metrics_json FROM runs
    WHERE kind = ? AND {ENDED} AND git_sha IS NOT DISTINCT FROM ?
      AND json_extract_string(config_json, '$.model') = ?
      {"".join(f" AND json_extract_string(config_json, '{p}') IS NOT DISTINCT FROM ?" for p in SAME_SETTINGS)}
    ORDER BY started_at DESC LIMIT 1
"""


def load(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any] | None]:
    """The latest showable run of each kind in :data:`SECTIONS`, or ``None`` for a kind without one."""
    end = holdout.DEFAULT_END.isoformat()
    out: dict[str, dict[str, Any] | None] = {}
    for kind, _, _ in SECTIONS:
        row = db.fetch_one(con, LATEST, [kind, end])
        if row is None:
            out[kind] = None
            continue
        config, metrics = json.loads(row[0]), json.loads(row[1] or "{}")
        run = {"config": config, "metrics": metrics, "started_at": row[2]}
        if kind == extended.KIND:
            settings = [config.get(p.removeprefix("$.")) for p in SAME_SETTINGS]
            models = {}
            for name in evaluate.REPORTED:
                found = db.fetch_one(con, LATEST_MODEL, [kind, end, row[3], name, *settings])
                if found:
                    models[name] = json.loads(found[0] or "{}")
            run["metrics"] = models
        out[kind] = run
    return out


# The tries count reads only these allow-lists, built from the public modules' own run kinds and idea ids,
# so rows another tool writes to a shared ``runs`` table are never counted or named. News-test kinds are
# left out: the dashboard shows their progress only.
PUBLIC_KINDS: tuple[str, ...] = (crossasset.RUN_KIND, markets.RUN_KIND, extended.KIND, boosting.RUN_KIND,
                                 rankaddon.RUN_KIND, spells.KIND)
PUBLIC_IDEAS: tuple[str, ...] = (crossasset.IDEA_ID, markets.IDEA_ID, extended.IDEA_ID, boosting.IDEA_ID,
                                 rankaddon.IDEA_ID, episodes.IDEA_ID, incremental.IDEA_ID)
IDEA = "json_extract_string(config_json, '$.idea')"
TRIES = f"""
    SELECT kind, {IDEA} AS idea FROM runs
    WHERE {ENDED} AND (kind IN ({", ".join("?" * len(PUBLIC_KINDS))})
                       OR {IDEA} IN ({", ".join("?" * len(PUBLIC_IDEAS))}))
"""


def tries(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """How many public ideas and ok runs are logged, with data up to :data:`holdout.DEFAULT_END` only.

    ``ideas`` counts distinct idea ids in the run configs; ``runs`` counts the ok runs of a public kind or
    idea. Rows of any other kind or idea are filtered out in SQL and again here.
    """
    rows = con.execute(TRIES, [holdout.DEFAULT_END.isoformat(), *PUBLIC_KINDS, *PUBLIC_IDEAS]).fetchall()
    kept = [(kind, idea) for kind, idea in rows if kind in PUBLIC_KINDS or idea in PUBLIC_IDEAS]
    return {"ideas": len({idea for _, idea in kept if idea in PUBLIC_IDEAS}), "runs": len(kept)}


def tries_line(t: dict[str, int]) -> str:
    """One sentence on how many tries the shown ranges and p-values sit among."""
    def n(k: int, word: str) -> str:
        return f"{k} {word}{'' if k == 1 else 's'}"

    return (f"So far {n(t['ideas'], 'logged idea')} and {n(t['runs'], 'run')} (a lower bound; ranges and "
            "p-values shown are not adjusted for this many tries).")


# --------------------------------------------------------------------------- words


def _num(x: Any, fmt: str = ".3f") -> str:
    return "–" if x is None else f"{x:{fmt}}".replace("-", "−")


def _ranged(m: dict[str, Any], key: str, fmt: str = ".3f") -> str:
    if m.get(key) is None:
        return "–"
    if m.get(f"{key}_lo") is None or m.get(f"{key}_hi") is None:
        return f"{_num(m[key], fmt)} (no range)"
    return f"{_num(m[key], fmt)} ({_num(m[f'{key}_lo'], fmt)} to {_num(m[f'{key}_hi'], fmt)})"


def _verdict(m: dict[str, Any], key: str) -> str:
    lo, hi = m.get(f"{key}_lo"), m.get(f"{key}_hi")
    return "inconclusive" if lo is None or hi is None else holdout.verdict(lo, hi)


def gain_sentence(subject: str, m: dict[str, Any], key: str, against: str) -> str:
    """One sentence for an AUC difference, from its number and 95% range."""
    if m.get(key) is None:
        return f"{subject}: not enough out-of-sample history to compare with {against}."
    meaning = {
        "success": "the whole range is above zero, so it ranked warnings better",
        "wrong direction": "the whole range is below zero, so it ranked warnings worse",
        "inconclusive": "there is no clear evidence of a difference",
    }[_verdict(m, key)]
    return (f"{subject} changed out-of-sample AUC against {against} by "
            f"{_num(m[key], '+.3f')} (95% range {_num(m.get(f'{key}_lo'), '+.3f')} to "
            f"{_num(m.get(f'{key}_hi'), '+.3f')}): {meaning}.")


def spell_sentence(name: str, m: dict[str, Any]) -> str:
    """One sentence for a model's alert spells."""
    if not m.get("n_spells"):
        return f"{name} never raised an alert out of sample."
    share = "an unknown share" if m.get("share_followed") is None else f"{m['share_followed']:.0%}"
    def count(key: str) -> int:
        return int(m.get(key) or 0)

    return (f"{name} raised {count('n_spells')} alert spells (median {_num(m.get('median_spell_days'), 'g')} "
            f"days), {share} of those judged were followed by a shift, and of {count('n_caught')} caught "
            f"shifts {count('n_new')} had a new alert and {count('n_running')} an alert already on.")


def market_sentence(market: str, res: dict[str, Any]) -> str:
    """One sentence for one market's AUC gains over its own volatility spike."""
    n = res.get("n_onsets", 0)
    found = [f"{NAMES.get(model, model)} {_num(scores.get('auc_gain'), '+.3f')} "
             f"({res.get('verdict_auc_gain', {}).get(model, 'inconclusive')})"
             for model, scores in res.get("models", {}).items() if model != markets.BASE_MODEL]
    few = f", too few to judge shifts caught (under {holdout.MIN_ONSETS})"
    return (f"On {market} ({n} shifts scored{few if n < holdout.MIN_ONSETS else ''}), the AUC gain "
            f"over its own volatility spike was: {'; '.join(found) or 'not scored'}.")


def label_text(run: dict[str, Any], idea: str | None) -> str:
    """The run's own label if it logged one, else exploratory under its pre-declared idea id."""
    logged = run["metrics"].get("label") if idea is None else None
    if logged:
        return str(logged)
    return "Exploratory" + (f", pre-declared in `docs/HOLDOUT_LOG.md` (idea `{idea}`)." if idea else ".")


# --------------------------------------------------------------------------- sections


def _table(rows: dict[str, dict[str, Any]], index: str) -> None:
    st.dataframe(pd.DataFrame(rows).T.rename_axis(index))


def _crossasset(m: dict[str, Any]) -> None:
    st.markdown(gain_sentence("Adding the cross-asset features", m, "auc_diff", "the volatility spike alone"))
    st.dataframe(pd.DataFrame({"Result": {
        "AUC, volatility only (A)": _ranged(m, "auc_A"),
        "AUC, with cross-asset (B)": _ranged(m, "auc_B"),
        "B − A": _ranged(m, "auc_diff", "+.3f"),
        "Days scored": _num(m.get("n_days"), ",d"),
        "Verdict": _verdict(m, "auc_diff"),
    }}))


def _markets(m: dict[str, Any]) -> None:
    rows = {}
    for market, res in m.get("markets", {}).items():
        for model, scores in res.get("models", {}).items():
            if model == markets.BASE_MODEL:
                continue
            rows[f"{market}: {NAMES.get(model, model)}"] = {
                "AUC": _ranged(scores, "auc"), "AUC gain": _ranged(scores, "auc_gain", "+.3f"),
                "Shifts scored": res.get("n_onsets", 0),
                "Verdict": res.get("verdict_auc_gain", {}).get(model, "inconclusive"),
            }
        st.markdown(market_sentence(market, res))
    if rows:
        _table(rows, "Market and model")


def _extended(m: dict[str, Any]) -> None:
    rows = {}
    for model, res in m.items():
        name = NAMES.get(model, model)
        n = res.get("n_events")
        dmd = model in extended.DMD_MODELS
        if dmd:
            st.markdown(gain_sentence(f"{name}, on the longer history,", res, "auc_gain",
                                      "the volatility spike"))
        rows[name] = {
            "AUC": _ranged(res, "auc"),
            "AUC gain": "Baseline" if model == extended.BASE_MODEL else _ranged(res, "auc_gain", "+.3f"),
            "Shifts scored": _num(n, "d"),
            "Shifts caught (share)": "–" if not n else _ranged(res, "event_recall", ".0%") +
            (" (inconclusive)" if n < holdout.MIN_ONSETS else ""),
            "Verdict": _verdict(res, "auc_gain") if dmd else "–",
        }
    _table(rows, "Model")


def _boosting(m: dict[str, Any]) -> None:
    st.markdown(gain_sentence("Gradient boosting", m, "auc_gain", "the volatility spike"))
    ev = m.get("events") or {}
    n = ev.get("n_events")
    chance = next((r for r in m.get("chance") or [] if r.get("model") == boosting.MODEL), {})
    st.dataframe(pd.DataFrame({"Result": {
        "AUC, boosting": _ranged(m, "auc"),
        "AUC, volatility spike": _ranged(m, "auc_base"),
        "AUC gain": _ranged(m, "auc_gain", "+.3f"),
        "Shifts scored": _num(n, "d"),
        "Shifts caught (share)": "–" if not n else _ranged(ev, "event_recall", ".0%") +
        (" (inconclusive)" if n < holdout.MIN_ONSETS else ""),
        "Chance check p (shifts caught)": _num(chance.get("event_recall_p")),
        "Verdict": _verdict(m, "auc_gain"),
    }}))


def _spells(m: dict[str, Any]) -> None:
    rows = {}
    for model, res in m.get("summary", {}).items():
        name = NAMES.get(model, model)
        st.markdown(spell_sentence(name, res))
        rows[name] = {
            "Spells": _num(res.get("n_spells"), "g"),
            "Median spell (days)": _num(res.get("median_spell_days"), "g"),
            "Followed by a shift": _num(res.get("share_followed"), ".0%"),
            "Caught: new alert": _num(res.get("n_new"), "g"),
            "Caught: already on": _num(res.get("n_running"), "g"),
        }
    if rows:
        _table(rows, "Model")
    st.caption("Descriptive only: no ranges and no verdict were logged for this diagnostic.")


SHOW = {crossasset.RUN_KIND: _crossasset, markets.RUN_KIND: _markets, extended.KIND: _extended,
        boosting.RUN_KIND: _boosting, spells.KIND: _spells}


def show(runs: dict[str, dict[str, Any] | None], counts: dict[str, int] | None = None) -> None:
    """One section per kind: the logged numbers, or how to run it. ``counts`` is :func:`tries`."""
    st.caption(f"Latest logged runs, read from the database; days up to {holdout.DEFAULT_END.isoformat()} "
               "only. Brackets show 95% ranges.")
    if counts is not None:
        st.markdown(tries_line(counts))
    for kind, idea, heading in SECTIONS:
        st.subheader(heading)
        run = runs.get(kind)
        if run is None:
            st.info(f"not run yet — run `make {kind}`")
            continue
        st.caption(f"{label_text(run, idea)} Run {run['started_at']:%d %b %Y}, data to "
                   f"{run['config']['end']}.")
        SHOW[kind](run["metrics"])
