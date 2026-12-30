"""Extended-history evaluation from 2005 (holdout log idea ``extended-history``).

The same walk-forward as :mod:`regime_net.evaluate` (models, purged expanding folds, fold thresholds,
frozen labels), run over a longer history in which some symbols start later (HYG, UUP, SLV and USO
began trading around 2006-2007). It is logged as its own run kind, :data:`KIND`, so earlier
``walk_forward`` runs are untouched. Only days up to :data:`regime_net.holdout.DEFAULT_END` are used.

Universe rules (``--universe-rule``):

* ``available`` (this module's default): each fold's DMD universe is the model-universe symbols that
  have a daily return on every SPY trading day from the first return through the fold's test end,
  i.e. over the fold's whole expanding training window plus its test window. A symbol is never added
  inside a window, missing bars are never filled, and the fold's threshold is fitted on the same
  universe's scores. Because the training window always starts at the first day, a symbol that starts
  after it never enters; one with a gap leaves every fold whose window holds the gap.
* ``fixed``: :mod:`regime_net.evaluate`'s rule: drop every day on which any symbol is missing, then use
  every symbol in every fold.

``vol_spike_20d`` and ``vol_spike_persist3`` use SPY only and are unaffected by the rule.

When every symbol has every day, both rules give exactly the results of
:func:`regime_net.evaluate.run_evaluation` (the tests check this).

CLI::

    python -m regime_net.extended                 # from 2005-01-01, rule "available"
    python -m regime_net.extended --universe-rule fixed
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_net import db, dmd, evaluate, holdout, labels
from regime_net.config import Settings
from regime_net.evaluate import WalkForwardConfig

log = logging.getLogger(__name__)

IDEA_ID = "extended-history"
KIND = "extended"
EXTENDED_START = date(2005, 1, 1)
UNIVERSE_RULES: tuple[str, ...] = ("available", "fixed")
DMD_MODELS: tuple[str, ...] = ("hankel_dmd_shift", "dmd_recon_error")
BASE_MODEL = "vol_spike_20d"


# --------------------------------------------------------------------------- data


def load_returns(
    con, symbols: Sequence[str] | None = None, start: datetime | None = None, end: datetime | None = None,
) -> pd.DataFrame:
    """Wide daily log returns like :func:`regime_net.db.load_log_returns`, but rows are kept when only
    some symbols have a bar. A missing bar stays NaN (never filled), and so does the return on the
    day after it; days before a symbol's first bar are NaN."""
    query = "SELECT symbol, ts, adj_close FROM prices WHERE 1=1"
    params: list[Any] = []
    if symbols:
        query += f" AND symbol IN ({', '.join('?' for _ in symbols)})"
        params.extend(symbols)
    if start is not None:
        query += " AND ts >= ?"
        params.append(start)
    if end is not None:
        query += " AND ts <= ?"
        params.append(end)
    long = con.execute(query + " ORDER BY ts", params).df()
    if long.empty:
        return pd.DataFrame()
    wide = long.pivot(index="ts", columns="symbol", values="adj_close").sort_index()
    return np.log(wide).diff().dropna(how="all")


def available_universe(
    returns: pd.DataFrame, upto: pd.Timestamp, reference_symbol: str = "SPY"
) -> tuple[str, ...]:
    """Symbols with a return on every reference-symbol day from the first row through ``upto``."""
    r = returns.loc[(returns.index <= upto) & returns[reference_symbol].notna()]
    return tuple(c for c in returns.columns if r[c].notna().all())


def first_return_dates(returns: pd.DataFrame) -> dict[str, pd.Timestamp | None]:
    return {c: returns[c].first_valid_index() for c in returns.columns}


# --------------------------------------------------------------------------- walk-forward


def _dmd_scores(returns: pd.DataFrame, cfg: WalkForwardConfig) -> dict[str, pd.Series]:
    if returns.isna().any().any():
        raise ValueError("DMD universe has missing returns inside its window")
    feats = dmd.baseline_features(returns, cfg.dmd_window, cfg.dmd_delays)
    return {"hankel_dmd_shift": evaluate.dmd_shift_score(feats, cfg),
            "dmd_recon_error": evaluate.recon_error_score(feats, cfg)}


def fold_starts(index: pd.Index, cfg: WalkForwardConfig) -> list[int]:
    """Row positions where test folds start, exactly as :func:`regime_net.evaluate.walk_forward`."""
    first = cfg.min_train
    if cfg.test_start is not None:
        first = max(first, int(index.searchsorted(pd.Timestamp(cfg.test_start))))
    return list(range(first, len(index), cfg.step))


def walk_forward_by_fold(
    fold_scores: Sequence[pd.Series], target: pd.Series, horizon: int, starts: Sequence[int], step: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """:func:`regime_net.evaluate.walk_forward` where fold ``k`` reads its own score series
    ``fold_scores[k]`` (training and test rows from the same series, so from the same universe)."""
    preds, folds = [], []
    for k, (i, score) in enumerate(zip(starts, fold_scores, strict=True)):
        df = pd.DataFrame({"score": score, "y": target.reindex(score.index)})
        train = df.iloc[: max(i - horizon, 0)]
        test = df.iloc[i: i + step]
        thr = evaluate.fit_threshold(train["score"], train["y"])
        preds.append(test.assign(threshold=thr, alert=test["score"] > thr, fold=k))
        folds.append({
            "fold": k, "train_end": df.index[i - 1], "test_start": test.index[0],
            "test_end": test.index[-1], "n_train": len(train),
            "n_train_pos": int((train["y"] > 0.5).sum()), "threshold": thr,
        })
    if not preds:
        return pd.DataFrame(columns=["score", "y", "threshold", "alert", "fold"]), folds
    return pd.concat(preds), folds


def available_scores(
    returns: pd.DataFrame, cfg: WalkForwardConfig, reference_symbol: str = "SPY",
) -> tuple[dict[str, pd.Series], list[int], list[tuple[str, ...]], dict[str, list[pd.Series]]]:
    """Aligned scores, fold starts, each fold's DMD universe and each fold's DMD score series.

    Days are aligned on ``vol_spike_20d`` plus the DMD scores of the smallest fold universe (the one
    complete over every day). DMD scores are causal, so one fit per distinct universe, run up to the
    last test day of the folds that use it, gives every such fold its exact scores.
    """
    ref = returns[reference_symbol]
    vol = evaluate.vol_spike_score(ref, cfg.vol_window, cfg.score_lookback, cfg.score_min_periods)
    smallest = available_universe(returns, returns.index[-1], reference_symbol)
    if len(smallest) < 2:
        raise ValueError(f"only {smallest} have complete data; DMD needs at least 2 symbols")
    cache: dict[tuple[str, ...], dict[str, pd.Series]] = {smallest: _dmd_scores(returns[list(smallest)], cfg)}
    aligned = evaluate.align_scores({BASE_MODEL: vol, **cache[smallest]})
    index = aligned[BASE_MODEL].index
    starts = fold_starts(index, cfg)
    stops = [min(i + cfg.step, len(index)) for i in starts]
    universes = [available_universe(returns, index[s - 1], reference_symbol) for s in stops]
    for u in dict.fromkeys(universes):
        if u not in cache:
            upto = max(index[s - 1] for s, uu in zip(stops, universes, strict=True) if uu == u)
            cache[u] = _dmd_scores(returns.loc[returns.index <= upto, list(u)], cfg)
    per_fold: dict[str, list[pd.Series]] = {m: [] for m in DMD_MODELS}
    for s, u in zip(stops, universes, strict=True):
        for m in DMD_MODELS:
            score = cache[u][m].reindex(index[:s])
            if score.isna().any():
                raise ValueError(f"{m} has no score on some fold days for universe {u}")
            per_fold[m].append(score)
    return aligned, starts, universes, per_fold


# --------------------------------------------------------------------------- orchestration


def run_extended(
    con,
    returns: pd.DataFrame,
    cfg: WalkForwardConfig | None = None,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = holdout.DEFAULT_END,
    universe_rule: str = "available",
    kind: str = KIND,
    start: date | None = None,
) -> dict[str, dict[str, Any]]:
    """Walk-forward every model under ``universe_rule`` and log one ``kind`` run each.

    Returns metrics by model in the order of :data:`regime_net.evaluate.REPORTED`; each also carries
    ``fold_universes``, the shared ``episodes`` table and ``chance`` (not logged).
    """
    cfg = cfg or WalkForwardConfig()
    if universe_rule not in UNIVERSE_RULES:
        raise ValueError(f"universe_rule must be one of {UNIVERSE_RULES}, not {universe_rule!r}")
    if end > holdout.DEFAULT_END:
        raise ValueError(f"the extended run uses data through {holdout.DEFAULT_END} only, not {end}")
    holdout.check_holdout(end, None)
    ref_sym = spec.reference_symbol
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if start is not None:
        returns = returns.loc[returns.index >= pd.Timestamp(start)]
    if ref_sym not in returns:
        raise ValueError(f"reference symbol {ref_sym} not in returns")
    returns = returns.loc[returns[ref_sym].notna()]
    if universe_rule == "fixed":
        returns = returns.dropna(how="any")
    ref = returns[ref_sym]
    lab = labels.build_labels(ref, spec)

    run_ids: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    try:
        for name in evaluate.REPORTED:
            config = {
                "model": name, "idea": IDEA_ID, "universe_rule": universe_rule,
                "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                "label_fingerprint": spec.fingerprint(), "universe": list(returns.columns),
                "aligned_scores": True, "end": end.isoformat(),
                "start": start.isoformat() if start else None,
                "first_data_date": returns.index.min().date().isoformat(),
                "first_return": {k: v.date().isoformat() if v is not None else None
                                 for k, v in first_return_dates(returns).items()},
            }
            if name == evaluate.PERSIST_MODEL:
                config.update(base_model=evaluate.PERSIST_BASE, persist_k=evaluate.PERSIST_K)
            run_ids[name] = db.start_run(con, kind, config, test_start=cfg.test_start)

        aligned, starts, universes, per_fold = available_scores(returns, cfg, ref_sym)
        preds: dict[str, pd.DataFrame] = {}
        folds_by_model: dict[str, list[dict[str, Any]]] = {}
        scored: dict[str, dict[str, Any]] = {}
        for name in aligned:
            if name == BASE_MODEL:
                preds[name], folds_by_model[name] = evaluate.walk_forward(
                    aligned[name], lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start)
            else:
                preds[name], folds_by_model[name] = walk_forward_by_fold(
                    per_fold[name], lab["target"], spec.horizon, starts, cfg.step)
            scored[name] = evaluate.score_predictions(preds[name], lab["onset"], spec.horizon)
            if name == evaluate.PERSIST_BASE:
                raw = evaluate.vol_spike_score(ref, cfg.vol_window, cfg.score_lookback, cfg.score_min_periods)
                preds[evaluate.PERSIST_MODEL] = evaluate.persistence_predictions(raw, preds[name])
                folds_by_model[evaluate.PERSIST_MODEL] = folds_by_model[name]
                scored[evaluate.PERSIST_MODEL] = evaluate.score_predictions(
                    preds[evaluate.PERSIST_MODEL], lab["onset"], spec.horizon)
        evaluate.add_ranges(preds, scored)
        fold_universes = [list(u) for u in universes]
        for name, metrics in scored.items():
            folds = folds_by_model[name]
            metrics.update(model=name, run_id=run_ids[name], n_folds=len(folds), folds=folds,
                           universe_rule=universe_rule,
                           fold_universes=fold_universes if name in DMD_MODELS else [[ref_sym]] * len(folds))
            db.finish_run(con, run_ids[name], metrics,
                          train_end=folds[0]["train_end"] if folds else None,
                          test_start=folds[0]["test_start"] if folds else None)
            results[name] = metrics
        episodes = evaluate.episode_table(preds, lab["onset"])
        chance = evaluate.chance_recall(preds, lab["target"], lab["onset"], horizon=spec.horizon, end=end)
        for r in results.values():
            r["episodes"] = episodes
            r["chance"] = chance
    except Exception:
        for name, run_id in run_ids.items():
            if name not in results:
                db.finish_run(con, run_id, {"model": name}, status="failed")
        raise
    return results


def summary_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Per model: scored onsets, AUC, auc_gain vs vol_spike_20d with its range, and the verdict
    from the holdout log's reading rule (event recall inconclusive under 5 onsets)."""
    rows = {}
    for m, r in results.items():
        n = int(r["n_events"])
        rows[m] = {
            "onsets": n, "auc": f"{r['auc']:.3f}",
            "auc_gain [95%]": f"{r['auc_gain']:.3f} [{r['auc_gain_lo']:.3f}, {r['auc_gain_hi']:.3f}]",
            "auc_gain verdict": holdout.verdict(r["auc_gain_lo"], r["auc_gain_hi"])
            if m in DMD_MODELS else "-",
            "event_recall": f"{r['event_recall']:.3f}" if n else "-",
            "event claim": "inconclusive (<5 onsets)" if n < holdout.MIN_ONSETS else "scored",
        }
    return pd.DataFrame(rows).T


def universe_spans(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Each run of consecutive folds that shared one DMD universe."""
    r = next(m for name, m in results.items() if name in DMD_MODELS)
    rows: list[dict[str, Any]] = []
    for f, u in zip(r["folds"], r["fold_universes"], strict=True):
        if rows and rows[-1]["symbols"] == ", ".join(u):
            rows[-1].update(last_test_day=f["test_end"].date().isoformat(), folds=rows[-1]["folds"] + 1)
        else:
            rows.append({"first_test_day": f["test_start"].date().isoformat(),
                         "last_test_day": f["test_end"].date().isoformat(), "folds": 1,
                         "n_symbols": len(u), "symbols": ", ".join(u)})
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.extended",
                                     description="Walk-forward evaluation from 2005 (idea extended-history).")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--start", type=date.fromisoformat, default=holdout.data_start_for(IDEA_ID))
    parser.add_argument("--universe-rule", choices=UNIVERSE_RULES, default="available")
    args = parser.parse_args(argv)
    if args.start > EXTENDED_START:
        log.warning("--start %s is after %s: fewer onsets than the pre-declared run",
                    args.start, EXTENDED_START)

    con = db.connect(args.db)
    try:
        start = datetime.combine(args.start, datetime.min.time())
        returns = load_returns(con, settings.universe, start=start)
        if returns.empty:
            raise SystemExit("No prices in DB. Run "
                             "`regime-ingest prices --yfinance --start 2005-01-01` first.")
        results = run_extended(con, returns, end=holdout.DEFAULT_END, universe_rule=args.universe_rule,
                               start=args.start)
    finally:
        con.close()

    rule = holdout.reading_rules().get(IDEA_ID, "(no reading rule found in docs/HOLDOUT_LOG.md)")
    print(f"Idea {IDEA_ID!r}, data through {holdout.DEFAULT_END} (no holdout days). Reading rule: {rule}")
    first = {s: (d.date().isoformat() if d is not None else "none")
             for s, d in first_return_dates(returns).items()}
    print(f"\nFirst return per symbol (no filling before it): {first}")
    print(f"\nDMD universe by fold (rule {args.universe_rule!r})")
    print(universe_spans(results).to_string(index=False))
    print("\nTarget: does a regime shift start within 20 trading days? "
          f"{args.start} to {holdout.DEFAULT_END}")
    print(summary_table(results).to_string())
    chance = next(iter(results.values()))["chance"]
    print(f"\nBetter than chance? Alerts circularly shifted {chance.attrs['n_shifts']} times "
          f"(p: {evaluate.CHANCE_NOTE})")
    print(chance.round(3).to_string())
    print(f"\nPast stress episodes: alert in the {evaluate.EPISODE_LOOKBACK} trading days up to the onset")
    print(next(iter(results.values()))["episodes"].to_string())


if __name__ == "__main__":
    main()
