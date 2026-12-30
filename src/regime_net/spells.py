"""EXPLORATORY: are the warning models' alerts fresh warnings, or alerts that simply stay on?

Day-level precision and lead days reward an alert that never switches off: an alert running for
months "catches" the next onset with a 20-day lead. This diagnostic splits each model's out-of-sample
alert path into **spells** (maximal runs of consecutive alert days) and reports:

* ``n_spells``, the median spell length in trading days, and the share of spells *followed by an
  onset*: a labelled onset in ``(spell start, spell end + horizon]`` trading days, i.e. the spell has an
  alert day inside some onset's ``horizon``-day warning window. Spells whose follow-up window runs past
  the last labelled day are not judged.
* For each **caught onset** (the same rule as :func:`evaluate.score_predictions`: an alert on one of the
  ``horizon`` trading days before the onset): ``new`` if the spell holding the window's first alert
  started inside that window, ``running`` if it started earlier; for running spells, ``age_days`` is the
  trading days from the spell start to the onset. A spell already on at the first out-of-sample day has
  an unknown start (``left_censored``) and its age is a lower bound.

Frozen labels, data from ``settings.data_start`` through :data:`holdout.DEFAULT_END` only; the holdout is
never read. Descriptive only: no threshold or label changes follow from it. Logged as kind ``spells``.
Run with ``python -m regime_net.spells``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_net import db, labels
from regime_net.config import Settings
from regime_net.episodes import oos_predictions
from regime_net.evaluate import WalkForwardConfig
from regime_net.holdout import DEFAULT_END

log = logging.getLogger(__name__)

KIND = "spells"
DEFAULT_CFG = WalkForwardConfig()
LABEL = "EXPLORATORY: descriptive only; no threshold or label change follows from it."


# --------------------------------------------------------------------------- spells


def find_spells(alert: pd.Series) -> pd.DataFrame:
    """Maximal runs of consecutive ``True`` rows: ``start`` and ``end`` positions (inclusive), ``days``."""
    a = np.asarray(alert, dtype=bool)
    edges = np.diff(np.concatenate([[0], a.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return pd.DataFrame({"start": starts, "end": ends, "days": ends - starts + 1})


def model_spells(pred: pd.DataFrame, onsets: pd.Series, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(spells, caught)`` for one model's out-of-sample predictions.

    ``spells``: one row per spell with dates, ``days``, ``left_censored``, ``judged`` and ``followed``.
    ``caught``: one row per caught onset with ``kind`` (``new`` / ``running``) and ``age_days``.
    """
    idx = onsets.index
    on = onsets.to_numpy(dtype=bool)
    alert = pred["alert"].astype(bool).reindex(idx, fill_value=False)
    oos = idx.isin(pred.index)
    first_oos = int(np.argmax(oos)) if oos.any() else 0
    sp = find_spells(alert.to_numpy())
    onset_pos = np.flatnonzero(on)

    rows = []
    for s, e, d in sp.itertuples(index=False):
        judged = e + horizon <= len(idx) - 1
        followed = bool(((onset_pos > s) & (onset_pos <= e + horizon)).any())
        rows.append({"start": idx[s].date().isoformat(), "end": idx[e].date().isoformat(), "days": int(d),
                     "left_censored": bool(s == first_oos), "judged": bool(judged),
                     "followed": followed if judged else None})
    spells = pd.DataFrame(rows, columns=["start", "end", "days", "left_censored", "judged", "followed"])

    spell_of = np.full(len(idx), -1)
    for k, (s, e, _d) in enumerate(sp.itertuples(index=False)):
        spell_of[s: e + 1] = k
    a = alert.to_numpy()
    caught = []
    for pos in onset_pos:
        if pos < horizon or not oos[pos - horizon: pos].all():
            continue                      # same eligibility as evaluate.score_predictions
        hits = np.flatnonzero(a[pos - horizon: pos])
        if not hits.size:
            continue
        k = spell_of[pos - horizon + hits[0]]
        start = int(sp.at[k, "start"])
        new = start >= pos - horizon
        caught.append({"onset": idx[pos].date().isoformat(), "spell_start": idx[start].date().isoformat(),
                       "kind": "new" if new else "running",
                       "age_days": None if new else int(pos - start),
                       "left_censored": bool(start == first_oos)})
    caught_df = pd.DataFrame(caught, columns=["onset", "spell_start", "kind", "age_days", "left_censored"])
    return spells, caught_df


def summarize(spells: pd.DataFrame, caught: pd.DataFrame) -> dict[str, Any]:
    judged = spells[spells["judged"]]
    n_followed = int(judged["followed"].astype(bool).sum())
    running = caught[caught["kind"] == "running"]
    ages = running["age_days"].astype(float)
    return {
        "n_spells": len(spells),
        "median_spell_days": float(spells["days"].median()) if len(spells) else float("nan"),
        "n_judged_spells": len(judged),
        "n_followed": n_followed,
        "share_followed": n_followed / len(judged) if len(judged) else float("nan"),
        "n_caught": len(caught),
        "n_new": int((caught["kind"] == "new").sum()),
        "n_running": len(running),
        "median_running_age_days": float(ages.median()) if len(ages) else float("nan"),
    }


# --------------------------------------------------------------------------- orchestration


def run_spells(
    returns: pd.DataFrame,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
) -> dict[str, Any]:
    """Spell summary per model in ``evaluate.REPORTED`` on returns up to ``end`` (never past DEFAULT_END)."""
    if end > DEFAULT_END:
        raise ValueError(f"end {end} is past {DEFAULT_END}; this analysis never reads the holdout")
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if spec.reference_symbol not in returns:
        raise ValueError(f"reference symbol {spec.reference_symbol} not in returns")
    lab = labels.build_labels(returns[spec.reference_symbol], spec)
    preds = oos_predictions(returns, lab, cfg, spec)
    spells, caught, summary = {}, {}, {}
    for m, p in preds.items():
        spells[m], caught[m] = model_spells(p, lab["onset"], spec.horizon)
        summary[m] = summarize(spells[m], caught[m])
    return {"end": end.isoformat(), "horizon": spec.horizon, "spells": spells, "caught": caught,
            "summary": pd.DataFrame(summary)}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.spells",
                                     description="EXPLORATORY: alert spells and new vs running alerts")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=504)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--test-start", type=date.fromisoformat, default=settings.eval_start)
    args = parser.parse_args(argv)
    cfg = WalkForwardConfig(min_train=args.min_train, step=args.step, test_start=args.test_start,
                            dmd_window=args.window, dmd_delays=args.delays)
    spec = labels.FROZEN_SPEC
    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, settings.universe, start=settings.data_start)
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "universe": list(returns.columns),
                  "end": DEFAULT_END.isoformat(), "data_start": settings.data_start.isoformat(),
                  "first_data_date": returns.index.min().date().isoformat(), "exploratory": True}
        run_id = db.start_run(con, KIND, config, test_start=cfg.test_start)
        try:
            res = run_spells(returns, cfg, spec)
        except Exception:
            db.finish_run(con, run_id, {}, status="failed")
            raise
        db.finish_run(con, run_id, {
            "label": LABEL,
            "summary": res["summary"].to_dict(),
            "caught": {m: c.to_dict(orient="records") for m, c in res["caught"].items()},
        })
    finally:
        con.close()

    print(LABEL)
    print(f"Alert spells (runs of consecutive out-of-sample alert days), data {settings.data_start} "
          f"to {DEFAULT_END}. 'Followed' = an onset within {spec.horizon} trading days after a spell day.")
    print(res["summary"].round(3).to_string())
    for m, c in res["caught"].items():
        print(f"\n{m}: caught onsets; 'new' = spell started inside the {spec.horizon}-day window, "
              "'running' = already on before it (age_days = spell start to onset)")
        print(c.to_string(index=False) if len(c) else "no caught onsets")
    print(f"\n{LABEL}")


if __name__ == "__main__":
    main()
