"""Pure-math regime baseline: Hankel (time-delay) DMD, correlation graphs and a daily shift score.

Pipeline, for each trading day ``t`` and using only returns ``<= t``:

1. Take the trailing ``window`` of returns and z-score it with that window's own statistics.
2. Build a Hankel (time-delay) embedding with ``delays`` lags and run exact DMD on it, choosing
   the SVD rank automatically (Gavish–Donoho optimal hard threshold by default).
3. Build a thresholded correlation graph of the same window and compute its density, clustering,
   Fiedler value and correlation eigenvalue gap.
4. Turn the features into a **shift score**: the mean of causal robust z-scores (against the
   previous ``lookback`` days) of spectral-radius jumps, unstable-mode count, graph density
   and eigenvalue gap. Higher means more unusual: more coupling and less stable dynamics.

No step fits parameters to labels, so the score is unsupervised. The walk-forward harness
in ``evaluate.py`` only learns an alert threshold on top of it.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd

from regime_net import db
from regime_net.config import Settings

log = logging.getLogger(__name__)

RankMethod = Literal["gavish_donoho", "energy"]
_REL_TOL = 1e-10
_EPS = 1e-12


@dataclass(frozen=True)
class DMDResult:
    eigenvalues: np.ndarray       # (r,) complex discrete-time eigenvalues
    modes: np.ndarray             # (n_rows, r) complex DMD modes (Hankel rows if delays > 1)
    rank: int
    reconstruction_error: float   # relative one-step-ahead error on the window

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(self.eigenvalues))) if self.rank else 0.0


# --------------------------------------------------------------------------- embedding & rank


def hankel_embed(X: np.ndarray, delays: int) -> np.ndarray:
    """Time-delay embedding of ``X`` (n_features, m) into shape (n_features * delays, m - delays + 1).

    Block ``k`` (rows ``k*n:(k+1)*n``) of column ``j`` is ``X[:, j + k]``. ``delays=1`` returns ``X``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (n_features, n_snapshots)")
    n_snap = X.shape[1]
    if not 1 <= delays <= n_snap:
        raise ValueError(f"delays must be in [1, {n_snap}], got {delays}")
    cols = n_snap - delays + 1
    return np.vstack([X[:, k:k + cols] for k in range(delays)])


def _numerical_rank(s: np.ndarray) -> int:
    if s.size == 0 or not np.all(np.isfinite(s)) or s[0] <= np.finfo(float).tiny:
        return 0
    return int(np.sum(s > s[0] * _REL_TOL))


def _gavish_donoho_omega(beta: float) -> float:
    """Approximate optimal hard-threshold coefficient for unknown noise (Gavish & Donoho, 2014)."""
    return 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43


def select_rank(
    s: np.ndarray,
    shape: tuple[int, int],
    method: RankMethod = "gavish_donoho",
    energy: float = 0.99,
    max_rank: int | None = None,
) -> int:
    """Choose an SVD truncation rank from singular values ``s`` (sorted descending).

    * ``gavish_donoho``: keep ``s > ω(β)·median(s)``, with β the aspect ratio of ``shape``.
    * ``energy``: the smallest rank that keeps ``energy`` of the total ``Σ s²``.

    Returns 0 for an all-zero or non-finite input. Otherwise the result is at least 1, at most
    ``max_rank``, and never more than the numerical rank.
    """
    s = np.asarray(s, dtype=float)
    numerical = _numerical_rank(s)
    if numerical == 0:
        return 0
    if max_rank is not None and max_rank < 1:
        raise ValueError("max_rank must be >= 1")
    if method == "energy":
        if not 0.0 < energy <= 1.0:
            raise ValueError("energy must be in (0, 1]")
        e = s[:numerical] ** 2
        cum = np.cumsum(e) / e.sum()
        r = int(np.searchsorted(cum, energy - 1e-12) + 1)
    elif method == "gavish_donoho":
        beta = min(shape) / max(shape)
        r = int(np.sum(s > _gavish_donoho_omega(beta) * np.median(s)))
    else:
        raise ValueError(f"unknown rank method: {method!r}")
    r = max(r, 1)
    if max_rank is not None:
        r = min(r, max_rank)
    return min(r, numerical)


# --------------------------------------------------------------------------- DMD


def fit_dmd(
    X: np.ndarray,
    rank: int | RankMethod | None = None,
    energy: float = 0.99,
    max_rank: int | None = None,
) -> DMDResult:
    """Exact DMD on snapshot matrix ``X`` of shape ``(n_rows, n_snapshots)``.

    ``rank`` can be an int (capped at the numerical rank), a :data:`RankMethod`, or None
    (energy criterion with ``energy``).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 3:
        raise ValueError("X must be 2-D with at least 3 snapshots")
    X1, X2 = X[:, :-1], X[:, 1:]
    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    if rank is None:
        r = select_rank(s, X1.shape, "energy", energy, max_rank)
    elif isinstance(rank, str):
        r = select_rank(s, X1.shape, rank, energy, max_rank)
    else:
        if rank < 0:
            raise ValueError("rank must be >= 0")
        r = min(int(rank), _numerical_rank(s))
    if r == 0:
        return DMDResult(np.array([], dtype=complex), np.empty((X.shape[0], 0)), 0, 1.0)

    U_r, s_r, V_r = U[:, :r], s[:r], Vh[:r].conj().T
    A_tilde = U_r.conj().T @ X2 @ V_r / s_r
    eigvals, W = np.linalg.eig(A_tilde)
    modes = (X2 @ V_r / s_r) @ W

    X2_hat = U_r @ A_tilde @ (U_r.conj().T @ X1)
    denom = np.linalg.norm(X2) or 1.0
    return DMDResult(eigvals, modes, r, float(np.linalg.norm(X2 - X2_hat) / denom))


def fit_hankel_dmd(
    X: np.ndarray,
    delays: int = 5,
    rank: int | RankMethod | None = "gavish_donoho",
    **kwargs,
) -> DMDResult:
    """DMD on the time-delay embedding of ``X`` (n_features, n_snapshots)."""
    H = hankel_embed(X, delays)
    if H.shape[1] < 3:
        raise ValueError(f"need >= delays + 2 = {delays + 2} snapshots, got {np.shape(X)[1]}")
    return fit_dmd(H, rank=rank, **kwargs)


def _standardize(w: np.ndarray) -> np.ndarray:
    std = w.std(axis=0)
    return (w - w.mean(axis=0)) / np.where(std > _EPS, std, 1.0)


def rolling_dmd_features(
    returns: pd.DataFrame,
    window: int = 60,
    delays: int = 5,
    rank: int | RankMethod | None = "gavish_donoho",
    standardize: bool = True,
) -> pd.DataFrame:
    """Hankel-DMD diagnostics over a trailing window, one row per window end.

    Columns: ``spectral_radius``, ``n_unstable`` (|λ| > 1), ``recon_error``, ``rank``.
    """
    cols = ["spectral_radius", "n_unstable", "recon_error", "rank"]
    if len(returns) < window:
        return pd.DataFrame(columns=cols, index=pd.Index([], name=returns.index.name or "ts"))
    values = returns.to_numpy(dtype=float)
    rows = []
    for end in range(window, len(returns) + 1):
        w = values[end - window:end]
        res = fit_hankel_dmd((_standardize(w) if standardize else w).T, delays=delays, rank=rank)
        rows.append({
            "ts": returns.index[end - 1],
            "spectral_radius": res.spectral_radius,
            "n_unstable": int(np.sum(np.abs(res.eigenvalues) > 1.0 + 1e-9)),
            "recon_error": res.reconstruction_error,
            "rank": res.rank,
        })
    return pd.DataFrame(rows).set_index("ts")


# --------------------------------------------------------------------------- correlation graphs


def _clean_corr(returns: pd.DataFrame) -> pd.DataFrame:
    corr = returns.corr().fillna(0.0)
    arr = corr.to_numpy(copy=True)       # pandas copy-on-write makes .values read-only
    np.fill_diagonal(arr, 1.0)
    return pd.DataFrame(arr, index=corr.index, columns=corr.columns)


def _graph_from_corr(corr: pd.DataFrame, threshold: float) -> nx.Graph:
    g = nx.Graph()
    cols = list(corr.columns)
    g.add_nodes_from(cols)
    c = corr.to_numpy()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if abs(c[i, j]) >= threshold:
                g.add_edge(cols[i], cols[j], weight=float(c[i, j]))
    return g


def correlation_graph(returns: pd.DataFrame, threshold: float = 0.5) -> nx.Graph:
    """Graph whose edges join assets with |Pearson correlation| >= ``threshold``."""
    return _graph_from_corr(_clean_corr(returns), threshold)


def graph_features(g: nx.Graph) -> dict[str, float]:
    """Topology of the graph. Dense, well-connected graphs point to a 'risk-on/off' regime."""
    n = g.number_of_nodes()
    fiedler = 0.0
    if n >= 2:
        fiedler = float(np.sort(nx.laplacian_spectrum(g, weight=None))[1])
    return {
        "density": nx.density(g) if n >= 2 else 0.0,
        "avg_clustering": nx.average_clustering(g) if g.number_of_edges() else 0.0,
        "n_components": float(nx.number_connected_components(g)),
        "fiedler": fiedler,
    }


def correlation_spectrum_features(corr: np.ndarray) -> dict[str, float]:
    """Eigenvalue structure of the correlation matrix.

    ``corr_eig_gap = (λ1 − λ2) / n``: how far one common factor dominates.
    ``absorption = λ1 / n``: the share of variance explained by the top factor.
    """
    eig = np.sort(np.linalg.eigvalsh(np.asarray(corr, dtype=float)))[::-1]
    n = len(eig)
    if n == 0:
        return {"corr_eig_gap": 0.0, "absorption": 0.0}
    gap = (eig[0] - eig[1]) / n if n >= 2 else 0.0
    return {"corr_eig_gap": float(gap), "absorption": float(eig[0] / n)}


def rolling_graph_features(
    returns: pd.DataFrame, window: int = 60, threshold: float = 0.5
) -> pd.DataFrame:
    rows = []
    for end in range(window, len(returns) + 1):
        corr = _clean_corr(returns.iloc[end - window:end])
        rows.append({
            "ts": returns.index[end - 1],
            **graph_features(_graph_from_corr(corr, threshold)),
            **correlation_spectrum_features(corr.to_numpy()),
        })
    return pd.DataFrame(rows).set_index("ts") if rows else pd.DataFrame()


def baseline_features(
    returns: pd.DataFrame,
    window: int = 60,
    delays: int = 5,
    rank: int | RankMethod | None = "gavish_donoho",
    graph_threshold: float = 0.5,
) -> pd.DataFrame:
    """The full pure-math feature set that the narrative layer has to beat."""
    return rolling_dmd_features(returns, window, delays, rank).join(
        rolling_graph_features(returns, window, graph_threshold)
    )


# --------------------------------------------------------------------------- shift score


def _mad(a: np.ndarray) -> float:
    return float(np.median(np.abs(a - np.median(a))))


def causal_robust_z(
    x: pd.Series, lookback: int = 252, min_periods: int = 60, clip: float = 5.0
) -> pd.Series:
    """Robust z-score of ``x_t`` against ``x_{t-lookback..t-1}``, so today never scales itself.

    Scale is ``1.4826·MAD``, falling back to the std. On a flat history the result is ``±clip``
    for any deviation and 0 when unchanged. NaN until ``min_periods`` of history exist.
    """
    hist = x.astype(float).shift(1)
    roll = hist.rolling(lookback, min_periods=min_periods)
    med = roll.median()
    scale = 1.4826 * roll.apply(_mad, raw=True)
    scale = scale.where(scale > _EPS, roll.std())
    dev = x.astype(float) - med
    flat = scale.isna() | (scale <= _EPS)
    z = (dev / scale.where(~flat)).where(~flat, np.sign(dev) * clip)
    return z.where(med.notna()).clip(-clip, clip)


SHIFT_COMPONENTS: tuple[str, ...] = ("sr_jump", "n_unstable", "density", "eig_gap")


def shift_score(
    features: pd.DataFrame,
    lookback: int = 252,
    min_periods: int = 60,
    jump_lag: int = 5,
) -> pd.DataFrame:
    """Daily regime-shift score: the mean of causal robust z-scores of the stress-signed components.

    Returns columns ``z_<component>`` and ``shift_score``. It is NaN until every component has warmed up.
    """
    comps = pd.DataFrame({
        "sr_jump": features["spectral_radius"].diff(jump_lag),
        "n_unstable": features["n_unstable"].astype(float),
        "density": features["density"],
        "eig_gap": features["corr_eig_gap"],
    })
    z = pd.DataFrame(
        {f"z_{c}": causal_robust_z(comps[c], lookback, min_periods) for c in SHIFT_COMPONENTS}
    )
    return z.assign(shift_score=z.mean(axis=1, skipna=False))


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-baseline")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args(argv)

    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, settings.universe, start=settings.data_start)
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"window": args.window, "delays": args.delays, "universe": settings.universe}
        run_id = db.start_run(con, "baseline", config)
        feats = baseline_features(returns, args.window, args.delays)
        feats = feats.join(shift_score(feats))
        metrics = {
            "n_windows": len(feats),
            "mean_rank": float(feats["rank"].mean()),
            "mean_spectral_radius": float(feats["spectral_radius"].mean()),
            "mean_recon_error": float(feats["recon_error"].mean()),
            "n_scored_days": int(feats["shift_score"].notna().sum()),
        }
        db.finish_run(con, run_id, metrics)
        cols = ["spectral_radius", "n_unstable", "rank", "density", "corr_eig_gap", "shift_score"]
        print(feats[cols].tail(10).round(4).to_string())
        log.info("run %s: %s", run_id, metrics)
    finally:
        con.close()


if __name__ == "__main__":
    main()
