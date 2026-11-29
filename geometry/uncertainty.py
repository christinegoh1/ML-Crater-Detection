"""Localization reliability from refit stability.  [Member B, core contribution 2]

Repeatedly refit random subsamples of the valid contour points and measure how much
the estimated center moves. Spread is a *stability proxy*, not a calibrated
probability; thresholds are chosen on validation data (select_threshold) and then
frozen before looking at held-out data.
"""
from __future__ import annotations

import numpy as np

from .border_refinement import FitResult, fit_crater, refine_circle


def bootstrap_spread(fit: FitResult, n_boot: int = 30, frac: float = 0.7,
                     loss: str = "soft_l1", seed: int = 0) -> float:
    """Radius-normalised spread of the refit centers (std of the center cloud / r).

    Returns +inf if no subsample could be fitted.
    """
    pts = fit.points
    if pts is None or len(pts) < 6 or not np.isfinite(fit.r):
        return float("inf")
    rng = np.random.default_rng(seed)
    k = max(6, int(frac * len(pts)))
    centers = []
    for _ in range(n_boot):
        idx = rng.choice(len(pts), size=k, replace=False)
        f = refine_circle(pts[idx], loss=loss, init=(fit.cx, fit.cy, fit.r))
        if f is not None:
            centers.append(f[:2])
    if len(centers) < 5:
        return float("inf")
    c = np.asarray(centers)
    spread_px = float(np.sqrt(c.var(axis=0).sum()))
    return spread_px / max(fit.r, 1.0)


def reliability_features(mask: np.ndarray, n_boot: int = 30, seed: int = 0,
                         loss: str = "soft_l1") -> dict | None:
    """Fit + stability features for one mask (the per-crater record used in E5)."""
    fit = fit_crater(mask, loss=loss, border_aware=True)
    if fit is None:
        return None
    spread = bootstrap_spread(fit, n_boot=n_boot, loss=loss, seed=seed) if np.isfinite(fit.r) else float("inf")
    return dict(cx=fit.cx, cy=fit.cy, r=fit.r, rms_over_r=fit.residual_rms / max(fit.r, 1.0)
                if np.isfinite(fit.r) else np.inf,
                n_points=fit.n_points, coverage_deg=fit.coverage_deg,
                clipped=len(fit.clipped_sides) > 0, spread_over_r=spread,
                geom_ok=fit.accepted, reason=fit.reason)


def select_threshold(spread: np.ndarray, error: np.ndarray, keep_fraction: float = 0.8) -> float:
    """Pick the spread threshold on VALIDATION data that retains `keep_fraction` of fits."""
    s = np.asarray(spread, float)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, keep_fraction)) if len(s) else float("inf")


def error_vs_retention(spread: np.ndarray, error: np.ndarray, n_points: int = 40):
    """Sweep the threshold: returns (retained_fraction, median_error, mean_error)."""
    s = np.asarray(spread, float)
    e = np.asarray(error, float)
    order = np.argsort(s)
    s, e = s[order], e[order]
    ks = np.unique(np.linspace(max(5, len(s) // 20), len(s), n_points).astype(int))
    return (ks / len(s),
            np.array([np.median(e[:k]) for k in ks]),
            np.array([np.mean(e[:k]) for k in ks]))
