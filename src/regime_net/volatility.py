"""Second target: how volatile will SPY be over the next 20 trading days?

Regime-shift onsets are rare, so they cannot settle whether a signal helps. Volatility has an outcome
every day, though neighboring outcomes overlap: ``n`` days hold only about ``n / 20`` separate ones.

* **Outcome** at ``t``: mean squared daily log return over ``t+1 .. t+20``. First known at ``t+20``.
* **Baseline** ``vol_har``: regression of log future variance on log variance over the past 5, 20 and
  60 days (a HAR-type model), refitted walk-forward on an expanding, purged window.
* **Adding a signal** (:func:`add_feature`): the HAR forecast plus **one** coefficient times the signal,
  learned only from earlier out-of-sample HAR errors. A signal wins only if it improves on HAR.
* **Main test of a signal** (:func:`signal_test`): does it line up with the HAR forecast's errors? This
  learns nothing, so it needs far fewer days than comparing losses. See ``docs/TEST_PLAN.md``.
* **Loss**: QLIKE on variance, ``v/f - log(v/f) - 1``. Zero is perfect; lower is better.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from regime_net import db, evaluate, uncertainty

_FLOOR = 1e-10
BASELINE = "vol_har"


@dataclass(frozen=True)
class VolConfig:
    horizon: int = 20
    lookbacks: tuple[int, ...] = (5, 20, 60)
    min_train: int = 504              # HAR training days before its first forecast
    min_train_feature: int = 126      # known HAR errors needed before a signal is used
    step: int = 63                    # days between refits
    test_start: date | None = None    # score only from this date; earlier days still train


def past_log_variance(returns: pd.Series, days: int) -> pd.Series:
    """Log of the mean squared return over the last ``days`` days, today included."""
    return np.log((returns.astype(float) ** 2).rolling(days).mean().clip(lower=_FLOOR))


def future_log_variance(returns: pd.Series, horizon: int) -> pd.Series:
    """Log of the mean squared return over ``t+1 .. t+horizon``. NaN until fully observed."""
    return past_log_variance(returns, horizon).shift(-horizon)


def har_forecast(returns: pd.Series, cfg: VolConfig) -> pd.Series:
    """Out-of-sample log-variance forecasts from the walk-forward HAR baseline."""
    X = pd.DataFrame({f"v{d}": past_log_variance(returns, d) for d in cfg.lookbacks}).dropna()
    y = future_log_variance(returns, cfg.horizon).reindex(X.index).to_numpy()
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    out = np.full(len(X), np.nan)
    for i in range(cfg.min_train + cfg.horizon, len(X), cfg.step):
        known = slice(0, i - cfg.horizon)            # outcomes fully observed before day i
        coef, *_ = np.linalg.lstsq(A[known], y[known], rcond=None)
        resid = y[known] - A[known] @ coef
        # Half the error variance turns a forecast of the log into a forecast of the mean variance.
        out[i:i + cfg.step] = A[i:i + cfg.step] @ coef + resid.var() / 2
    return pd.Series(out, index=X.index, name=BASELINE).dropna()


def add_feature(base: pd.Series, actual: pd.Series, feature: pd.Series, cfg: VolConfig) -> pd.Series:
    """``base`` plus one walk-forward coefficient times ``feature``. NaN before enough training days.

    There is no separate intercept: otherwise a signal could look useful merely by letting the
    baseline be recalibrated on recent data.
    """
    df = pd.DataFrame({"base": base, "y": actual.reindex(base.index), "x": feature.reindex(base.index)})
    df = df.dropna(subset=["base", "x"])
    err, x = (df["y"] - df["base"]).to_numpy(), df["x"].to_numpy(dtype=float)
    out = np.full(len(df), np.nan)
    for i in range(cfg.min_train_feature + cfg.horizon, len(df), cfg.step):
        known = slice(0, i - cfg.horizon)
        center = x[known].mean()
        dx, e = x[known] - center, err[known] - err[known].mean()
        var = dx @ dx
        slope = float(dx @ e / var) if var > 0 else 0.0
        out[i:i + cfg.step] = df["base"].to_numpy()[i:i + cfg.step] + slope * (x[i:i + cfg.step] - center)
    return pd.Series(out, index=df.index).dropna()


def signal_test(
    base: pd.Series, actual: pd.Series, feature: pd.Series, test_start: date | None = None,
    level: float = 0.95,
) -> dict[str, Any]:
    """Correlation of a signal with the baseline's errors (actual minus forecast log variance).

    Positive means volatility came in higher than the baseline expected when the signal was high.
    """
    err = actual.reindex(base.index) - base
    df = pd.DataFrame({"err": err, "x": feature.reindex(base.index)}).dropna()
    if test_start is not None:
        df = df.loc[pd.Timestamp(test_start):]
    if len(df) < 3:
        return {"corr": float("nan"), "corr_lo": float("nan"), "corr_hi": float("nan"), "n_days": len(df)}
    e, x = df["err"].to_numpy(), df["x"].to_numpy(dtype=float)

    def corr(rows: np.ndarray) -> float:
        a, b = e[rows] - e[rows].mean(), x[rows] - x[rows].mean()
        denom = np.sqrt((a @ a) * (b @ b))
        return float(a @ b / denom) if denom > 0 else float("nan")

    lo, hi = uncertainty.interval(corr, uncertainty.block_indices(len(df)), level)
    return {"corr": corr(np.arange(len(df))), "corr_lo": lo, "corr_hi": hi, "n_days": len(df)}


def qlike(actual_log_var: pd.Series, forecast_log_var: pd.Series) -> pd.Series:
    d = actual_log_var - forecast_log_var
    return np.exp(d) - d - 1


def compare(
    actual: pd.Series, forecasts: dict[str, pd.Series], cfg: VolConfig
) -> dict[str, dict[str, Any]]:
    """Loss of each forecast on identical days, and its paired improvement over ``vol_har``."""
    df = pd.concat({**forecasts, "actual": actual}, axis=1, join="inner").dropna()
    if cfg.test_start is not None:
        df = df.loc[pd.Timestamp(cfg.test_start):]
    if df.empty:
        return {}
    loss = {name: qlike(df["actual"], df[name]).to_numpy() for name in forecasts}
    idx = uncertainty.block_indices(len(df))
    base, out = loss[BASELINE], {}
    for name, own in loss.items():
        gain = base - own
        lo, hi = uncertainty.interval(lambda rows, g=gain: g[rows].mean(), idx)
        out[name] = {
            "qlike": float(own.mean()),
            # Percent lower loss than HAR; negative means worse.
            "gain_pct": float(100 * gain.mean() / base.mean()),
            "gain_pct_lo": 100 * lo / base.mean(), "gain_pct_hi": 100 * hi / base.mean(),
            "n_days": len(df), "n_separate_windows": len(df) // cfg.horizon,
            "test_start": df.index[0], "test_end": df.index[-1],
        }
    return out


def evaluate_signals(
    returns: pd.DataFrame, signals: dict[str, pd.Series], cfg: VolConfig, reference_symbol: str = "SPY"
) -> dict[str, dict[str, Any]]:
    """Metrics for the last-20-day forecast, HAR, and HAR plus each signal. Nothing is logged."""
    ref = returns[reference_symbol]
    actual, har = future_log_variance(ref, cfg.horizon), har_forecast(ref, cfg)
    forecasts = {"vol_last_20d": past_log_variance(ref, cfg.horizon), BASELINE: har}
    forecasts |= {f"vol_har+{name}": add_feature(har, actual, x, cfg) for name, x in signals.items()}
    results = compare(actual, forecasts, cfg)
    for name, x in signals.items():
        if results:
            results[f"vol_har+{name}"]["signal_test"] = signal_test(har, actual, x, cfg.test_start)
    return results


def vol_config(walk: evaluate.WalkForwardConfig) -> VolConfig:
    return VolConfig(min_train=walk.min_train, step=walk.step, test_start=walk.test_start)


def dmd_signals(scores: dict[str, pd.Series]) -> dict[str, pd.Series]:
    return {name: scores[name] for name in ("hankel_dmd_shift", "dmd_recon_error")}


def run_evaluation(
    con, returns: pd.DataFrame, walk: evaluate.WalkForwardConfig, reference_symbol: str = "SPY"
) -> dict[str, dict[str, Any]]:
    """Evaluate the DMD signals on this target; log one ``runs`` row per model (``vol_forecast``)."""
    cfg = vol_config(walk)
    signals = dmd_signals(evaluate.model_scores(returns, walk, reference_symbol))
    results = evaluate_signals(returns, signals, cfg, reference_symbol)
    for name, metrics in results.items():
        config = {"model": name, "vol": asdict(cfg), "walk_forward": asdict(walk),
                  "block_days": uncertainty.BLOCK_DAYS, "universe": list(returns.columns)}
        run_id = db.start_run(con, "vol_forecast", config, test_start=metrics["test_start"])
        db.finish_run(con, run_id, metrics)
        metrics["run_id"] = run_id
    return results
