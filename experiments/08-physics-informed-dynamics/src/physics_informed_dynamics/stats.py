"""Cluster (scenario-level) bootstrap for correlated window errors.

Windows from one episode share a trajectory, and episodes in one scenario
share physics and policy; treating windows as i.i.d. understates
uncertainty. We therefore resample *scenarios* with replacement and
recompute each metric on all windows of the drawn scenarios. Paired
comparisons draw the same scenarios for both models.
"""

import numpy as np


def _cluster_index(clusters: np.ndarray):
    labels, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(labels))]
    return labels, members


def rmse(sq: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(sq)))


def bootstrap_rmse(sq_errors: np.ndarray, clusters: np.ndarray, *, draws: int = 2000,
                   seed: int = 0, level: float = 0.95) -> dict:
    """sq_errors: per-window squared errors [N]. Returns point estimate and CI."""
    _, members = _cluster_index(clusters)
    sums = np.array([np.nansum(sq_errors[m]) for m in members])
    counts = np.array([np.isfinite(sq_errors[m]).sum() for m in members])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(members), size=(draws, len(members)))
    stats = np.sqrt(sums[pick].sum(1) / counts[pick].sum(1))
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": float(np.sqrt(sums.sum() / counts.sum())), "ci_low": float(lo),
            "ci_high": float(hi), "clusters": len(members)}


def paired_relative_reduction(sq_model: np.ndarray, sq_base: np.ndarray, clusters: np.ndarray, *,
                              draws: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Relative RMSE reduction 1 - RMSE_model / RMSE_base with a paired cluster CI."""
    _, members = _cluster_index(clusters)
    sm = np.array([np.nansum(sq_model[m]) for m in members])
    sb = np.array([np.nansum(sq_base[m]) for m in members])
    cm = np.array([np.isfinite(sq_model[m]).sum() for m in members])
    cb = np.array([np.isfinite(sq_base[m]).sum() for m in members])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(members), size=(draws, len(members)))
    ratio = np.sqrt(sm[pick].sum(1) / cm[pick].sum(1)) / np.sqrt(sb[pick].sum(1) / cb[pick].sum(1))
    est = 1 - np.sqrt(sm.sum() / cm.sum()) / np.sqrt(sb.sum() / cb.sum())
    lo, hi = np.quantile(1 - ratio, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi),
            "clusters": len(members), "probability_positive": float(np.mean(ratio < 1))}


def seed_summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n_seeds": int(len(v)),
            "values": v.tolist()}
