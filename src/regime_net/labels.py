"""Ground-truth regime labels, fixed before any modeling.

The thresholds follow common market conventions. They were **not** fitted to any data,
and certainly not to the 2025–2026 evaluation period:

* **Drawdown ≤ −10% from the trailing 252-day high.** This is the usual definition of a
  "correction" (a bear market is −20%).
* **21-day realized volatility ≥ 30% annualized.** This mirrors the widely used VIX ≥ 30
  "high-stress" level, using realized rather than implied volatility because we only have prices.

A day is in **stress** if either condition holds. A **regime-shift onset** is the first stress
day after at least ``onset_cooldown`` calm days. The prediction **target** at ``t`` is
"does an onset happen in ``(t, t + horizon]``?", and it is defined only on calm days.

Rules against look-ahead:
* ``stress`` and ``onset`` at ``t`` use only returns ``<= t``.
* ``target`` at ``t`` uses returns up to ``t + horizon``, so it is first *known* at ``t + horizon``.
  The walk-forward harness drops ("purges") training rows whose target is not yet known.

``tests/test_labels.py`` pins the spec's fingerprint. Changing a threshold breaks that test
on purpose: re-labeling is a research decision that must be explicit and recorded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class LabelSpec:
    version: str = "stress-v1"
    reference_symbol: str = "SPY"
    drawdown_lookback: int = 252
    drawdown_threshold: float = -0.10
    vol_window: int = 21
    vol_threshold: float = 0.30
    onset_cooldown: int = 21
    horizon: int = 20

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


FROZEN_SPEC = LabelSpec()


def realized_vol(returns: pd.Series, window: int) -> pd.Series:
    """Trailing annualized realized volatility of daily log returns."""
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def trailing_drawdown(returns: pd.Series, lookback: int) -> pd.Series:
    """Drawdown (≤ 0) from the highest level of the past ``lookback`` days, today included."""
    level = returns.cumsum()
    peak = level.rolling(lookback, min_periods=1).max()
    return np.exp(level - peak) - 1.0


def stress_onsets(stress: pd.Series, cooldown: int) -> pd.Series:
    """True on a stress day that follows at least ``cooldown`` calm days (trailing only)."""
    prior = stress.astype(float).shift(1).rolling(cooldown, min_periods=1).max().fillna(0.0)
    return stress & (prior == 0.0)


def forward_target(onsets: pd.Series, horizon: int) -> pd.Series:
    """1.0 if an onset happens in ``(t, t + horizon]``, else 0.0. NaN when not yet observable."""
    rev = onsets.astype(float).iloc[::-1].rolling(horizon, min_periods=horizon).max().iloc[::-1]
    return rev.shift(-1)


def build_labels(ref_returns: pd.Series, spec: LabelSpec = FROZEN_SPEC) -> pd.DataFrame:
    """Labels for one reference asset's daily log returns.

    Columns: ``drawdown``, ``realized_vol``, ``stress`` (bool), ``onset`` (bool) and
    ``target`` (float; NaN during warm-up, on stress days and in the last ``horizon`` rows).
    """
    ref_returns = ref_returns.astype(float)
    dd = trailing_drawdown(ref_returns, spec.drawdown_lookback)
    rv = realized_vol(ref_returns, spec.vol_window)
    stress = (dd <= spec.drawdown_threshold) | (rv >= spec.vol_threshold)
    onset = stress_onsets(stress, spec.onset_cooldown)
    target = forward_target(onset, spec.horizon)
    target = target.where(~stress & rv.notna())
    return pd.DataFrame(
        {"drawdown": dd, "realized_vol": rv, "stress": stress, "onset": onset, "target": target}
    )
