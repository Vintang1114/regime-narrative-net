"""Multi-market warnings: do the warning models work when the target is not SPY?

Spec, declared in ``docs/HOLDOUT_LOG.md`` (idea ``multi-market``) before this was run:

* The SAME frozen label spec (:data:`labels.FROZEN_SPEC`, unchanged) is applied to each market in
  :data:`MARKETS` by calling :func:`labels.build_labels` on that market's own daily log returns.
* The existing warning models (:data:`evaluate.MODELS`) are scored with that market as the target:
  ``vol_spike_20d`` on the market's own returns, the DMD scores on the full universe as before
  (:func:`evaluate.model_scores` with ``reference_symbol`` set to the market).
* Same purged expanding walk-forward (:func:`evaluate.walk_forward`), metrics
  (:func:`evaluate.score_predictions`, :func:`evaluate.add_ranges`) and chance check
  (:func:`evaluate.chance_recall`, 2000 circular shifts).
* Per market: AUC with its paired block range, ``auc_gain`` of each DMD model over that market's
  ``vol_spike_20d``, event recall and the chance check. Event claims under 5 onsets are inconclusive.
* Only days up to :data:`holdout.DEFAULT_END` (2025-12-31) are used.

Run with ``python -m regime_net.markets``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from regime_net import db, evaluate, holdout, labels
from regime_net.config import Settings
from regime_net.evaluate import WalkForwardConfig
from regime_net.holdout import DEFAULT_END

log = logging.getLogger(__name__)

IDEA_ID = "multi-market"
RUN_KIND = "markets"
MARKETS: tuple[str, ...] = ("QQQ", "IWM", "EEM", "TLT", "HYG", "GLD")
BASE_MODEL = evaluate.MODELS[0]          # vol_spike_20d: auc_gain is measured against it
DMD_MODELS: tuple[str, ...] = evaluate.MODELS[1:]
DEFAULT_CFG = WalkForwardConfig()


def run_market(
    returns: pd.DataFrame,
    market: str,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
) -> dict[str, Any]:
    """Every model of :data:`evaluate.MODELS` warning of ``market``'s own frozen-spec onsets.

    Returns ``{"market", "n_onsets", "models": {name: metrics}, "chance": DataFrame, "preds": {...}}``.
    """
    if end > DEFAULT_END:
        raise ValueError(f"end {end} is past {DEFAULT_END}; this comparison never reads the holdout")
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if market not in returns:
        raise ValueError(f"market {market} not in returns")
    lab = labels.build_labels(returns[market], spec)
    scores = evaluate.model_scores(returns, cfg, market)
    preds: dict[str, pd.DataFrame] = {}
    metrics: dict[str, dict[str, Any]] = {}
    folds: list[dict[str, Any]] = []
    for name in evaluate.MODELS:
        preds[name], folds = evaluate.walk_forward(
            scores[name], lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start)
        metrics[name] = evaluate.score_predictions(preds[name], lab["onset"], spec.horizon)
    evaluate.add_ranges(preds, metrics)
    if next(iter(preds.values())).empty:
        chance = pd.DataFrame()
    else:
        chance = evaluate.chance_recall(preds, lab["target"], lab["onset"], horizon=spec.horizon, end=end)
    return {
        "market": market, "n_onsets": int(metrics[BASE_MODEL]["n_events"]), "n_folds": len(folds),
        "train_end": folds[0]["train_end"] if folds else None,
        "test_start": folds[0]["test_start"] if folds else None,
        "models": metrics, "chance": chance, "preds": preds,
    }


def run_markets(
    returns: pd.DataFrame,
    markets: Sequence[str] = MARKETS,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
) -> dict[str, dict[str, Any]]:
    """:func:`run_market` for each market in ``returns``; a market with no prices is skipped and logged."""
    out = {}
    for m in markets:
        if m not in returns:
            log.warning("market %s has no prices; skipped", m)
            continue
        out[m] = run_market(returns, m, cfg, spec, end)
    return out


def _verdicts(res: dict[str, Any]) -> dict[str, str]:
    """Reading-rule verdict per DMD model on ``auc_gain`` (range above 0 is a success)."""
    nan = float("nan")
    return {name: holdout.verdict(res["models"][name].get("auc_gain_lo", nan),
                                  res["models"][name].get("auc_gain_hi", nan))
            for name in DMD_MODELS}


def summary(res: dict[str, Any]) -> dict[str, Any]:
    """JSON-ready per-market record (no predictions)."""
    chance = res["chance"]
    return {
        "n_onsets": res["n_onsets"], "n_folds": res["n_folds"],
        "event_claims": "inconclusive" if res["n_onsets"] < holdout.MIN_ONSETS else "scored",
        "models": res["models"], "verdict_auc_gain": _verdicts(res),
        "chance": chance.reset_index().to_dict(orient="records") if not chance.empty else [],
    }


def _cell(m: dict[str, Any], k: str) -> str:
    return f"{m[k]:.3f} [{m[k + '_lo']:.3f}, {m[k + '_hi']:.3f}]"


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.markets",
                                     description="Warning models with each of MARKETS as the target.")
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
        returns = db.load_log_returns(con, settings.universe, start=holdout.data_start_for(IDEA_ID))
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"idea": IDEA_ID, "markets": list(MARKETS), "models": list(evaluate.MODELS),
                  "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "universe": list(returns.columns),
                  "chance_shifts": evaluate.CHANCE_SHIFTS, "end": DEFAULT_END.isoformat(),
                  "first_data_date": returns.index.min().date().isoformat()}
        run_id = db.start_run(con, RUN_KIND, config, test_start=cfg.test_start)
        try:
            results = run_markets(returns, MARKETS, cfg, spec)
        except Exception:
            db.finish_run(con, run_id, {"idea": IDEA_ID}, status="failed")
            raise
        first = next((r for r in results.values() if r["n_folds"]), None)
        db.finish_run(con, run_id, {"idea": IDEA_ID, "markets": {m: summary(r) for m, r in results.items()}},
                      train_end=first["train_end"] if first else None,
                      test_start=first["test_start"] if first else None)
    finally:
        con.close()

    print(f"Idea {IDEA_ID}: frozen label spec per market, purged walk-forward, data to {DEFAULT_END}")
    for market, res in results.items():
        print(f"\n== {market} ==  scored onsets {res['n_onsets']}, folds {res['n_folds']}")
        if not res["n_folds"]:
            print("Not enough history yet.")
            continue
        ms = res["models"]
        gain = f"auc_gain vs {market} vol_spike"
        table = {name: {"AUC": _cell(m, "auc"), gain: _cell(m, "auc_gain") if name != BASE_MODEL else "-",
                        "event recall": _cell(m, "event_recall"), "events": m["n_events"]}
                 for name, m in ms.items()}
        print(pd.DataFrame(table).T.to_string())
        for name, v in _verdicts(res).items():
            print(f"  {name} auc_gain verdict: {v}")
        if res["n_onsets"] < holdout.MIN_ONSETS:
            print(f"  event claims inconclusive: {res['n_onsets']} onsets (< {holdout.MIN_ONSETS})")
        if not res["chance"].empty:
            print(f"  chance check ({evaluate.CHANCE_SHIFTS} circular shifts; p: {evaluate.CHANCE_NOTE})")
            print(res["chance"].round(3).to_string())


if __name__ == "__main__":
    main()
