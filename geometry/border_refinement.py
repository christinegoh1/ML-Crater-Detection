"""Occlusion-aware (image-border-aware) crater center estimation.  [Member B, core contribution 1]

Problem: when the camera frame cuts a crater, the segmentation mask has a straight
edge along the frame. Standard estimators (mask centroid, circle/ellipse fit on the
whole contour) treat that artificial edge as crater rim, so the estimated center is
dragged toward the image interior.

Method (fit_crater):
  1. Detect clipping: which frame sides the mask touches.
  2. Filter contour: drop boundary points lying on the frame (artificial edges).
  3. Fit the visible arc with geometric least squares,
         J(a, b, r) = sum_i rho( sqrt((x_i-a)^2 + (y_i-b)^2) - r ),
     with a linear loss (standard LS) or a robust loss (soft-L1), initialised
     from an algebraic fit, with an analytic Jacobian.
  4. Plausibility check: enough points, enough angular coverage, bounded radius
     and bounded residual. Otherwise the fit is REJECTED (a valid outcome).

The returned center may lie outside the image: that is the intended behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .centroid_baselines import kasa_circle, largest_contour, mask_centroid


@dataclass
class FitResult:
    cx: float
    cy: float
    r: float
    residual_rms: float          # RMS point-to-circle distance (px)
    n_points: int                # contour points used in the fit
    coverage_deg: float          # angular coverage of the used points about the fitted center
    clipped_sides: tuple = ()    # subset of ("left", "right", "top", "bottom")
    accepted: bool = True
    reason: str = "ok"
    points: np.ndarray = field(default=None, repr=False)  # points actually fitted

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy


def clipped_sides(mask: np.ndarray, margin: int = 1) -> tuple:
    """Frame sides that the mask touches (within `margin` pixels)."""
    H, W = mask.shape
    sides = []
    if mask[:, : margin + 1].any():
        sides.append("left")
    if mask[:, W - 1 - margin:].any():
        sides.append("right")
    if mask[: margin + 1, :].any():
        sides.append("top")
    if mask[H - 1 - margin:, :].any():
        sides.append("bottom")
    return tuple(sides)


def filter_border_points(points: np.ndarray, shape: tuple, tol: int = 1) -> np.ndarray:
    """Remove contour points that lie on the image frame (artificial straight edges)."""
    H, W = shape
    x, y = points[:, 0], points[:, 1]
    keep = (x > tol) & (x < W - 1 - tol) & (y > tol) & (y < H - 1 - tol)
    return points[keep]


def filter_straight_runs(points: np.ndarray, min_run: int | None = None) -> np.ndarray:
    """Remove long axis-aligned straight runs from an ORDERED closed contour.

    Besides the image frame, YOLO instance masks are cropped to the predicted bounding box,
    which leaves straight vertical/horizontal edges that are not crater rim. A pixelated circle
    only produces short flat runs (~sqrt(8r) px at its extremes), so runs longer than
    max(8, 0.2 * mask extent) are treated as artificial and dropped.
    """
    n = len(points)
    if n < 8:
        return points
    if min_run is None:
        ext = max(np.ptp(points[:, 0]), np.ptp(points[:, 1])) + 1
        min_run = int(max(8, 0.2 * ext))
    p = points.astype(int)
    nxt = np.roll(p, -1, axis=0)
    drop = np.zeros(n, bool)
    for axis in (0, 1):                      # axis 0: constant x (vertical run); 1: constant y
        same = p[:, axis] == nxt[:, axis]    # step i -> i+1 stays on the line
        if same.all():
            continue
        idx = (np.arange(n) + int(np.argmin(same)) + 1) % n   # start right after a run-breaking step
        run = [idx[0]]
        for k in range(1, n):
            if same[idx[k - 1]]:             # previous point -> this point stays on the line
                run.append(idx[k])
            else:
                if len(run) >= min_run:
                    drop[run] = True
                run = [idx[k]]
        if len(run) >= min_run:
            drop[run] = True
    return points[~drop]


def angular_coverage_deg(points: np.ndarray, cx: float, cy: float) -> float:
    """360 minus the largest empty angular gap of the points seen from (cx, cy)."""
    if len(points) < 2:
        return 0.0
    ang = np.sort(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    return float(360.0 - np.degrees(gaps.max()))


def refine_circle(points: np.ndarray, loss: str = "soft_l1", init=None):
    """Geometric circle fit with SciPy least_squares. Returns (a, b, r) or None."""
    if init is None:
        init = kasa_circle(points)
    if init is None:
        return None
    a0, b0, r0 = init
    # Guard against absurd algebraic initialisations on near-straight arcs.
    span = float(np.ptp(points[:, 0]) + np.ptp(points[:, 1]) + 1.0)
    r0 = float(np.clip(r0, 2.0, 10.0 * span))
    x, y = points[:, 0], points[:, 1]

    def resid(p):
        return np.hypot(x - p[0], y - p[1]) - p[2]

    def jac(p):
        d = np.maximum(np.hypot(x - p[0], y - p[1]), 1e-9)
        return np.column_stack([-(x - p[0]) / d, -(y - p[1]) / d, -np.ones_like(d)])

    f_scale = max(1.0, 0.03 * r0)
    try:
        sol = least_squares(resid, [a0, b0, r0], jac=jac, loss=loss, f_scale=f_scale,
                            bounds=([-np.inf, -np.inf, 1.0], [np.inf, np.inf, 20.0 * span]),
                            max_nfev=100)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.all(np.isfinite(sol.x)):
        return None
    return float(sol.x[0]), float(sol.x[1]), float(sol.x[2])


def fit_crater(mask: np.ndarray, loss: str = "soft_l1", border_aware: bool = True,
               min_points: int = 12, min_coverage_deg: float = 60.0,
               max_radius_ratio: float = 4.0, max_residual_ratio: float = 0.15,
               border_tol: int = 1, straight_filter: bool = True) -> FitResult | None:
    """Fit one crater mask. Returns None for an empty mask.

    border_aware=False reproduces an ordinary circle fit on all contour points
    (used as an ablation); True drops the artificial frame-edge points first.
    Rejected fits still return a FitResult (accepted=False, reason set) so that
    failure cases can be analysed.
    """
    pts_all = largest_contour(mask)
    if pts_all is None:
        return None
    sides = clipped_sides(mask)
    pts = pts_all
    if border_aware and sides:               # unclipped craters keep their full contour
        if straight_filter:                  # needs the ordered contour, so it runs first
            pts = filter_straight_runs(pts)
        pts = filter_border_points(pts, mask.shape, border_tol)

    def reject(reason, cx=np.nan, cy=np.nan, r=np.nan, rms=np.nan, cov=0.0):
        return FitResult(cx, cy, r, rms, len(pts), cov, sides, False, reason, pts)

    if len(pts) < min_points:
        c = mask_centroid(mask)
        return reject("too_few_points", *c)

    fit = refine_circle(pts, loss=loss)
    if fit is None:
        c = mask_centroid(mask)
        return reject("fit_failed", *c)
    a, b, r = fit
    res = np.hypot(pts[:, 0] - a, pts[:, 1] - b) - r
    rms = float(np.sqrt(np.mean(res ** 2)))
    cov = angular_coverage_deg(pts, a, b)

    ys, xs = np.nonzero(mask)
    extent = float(max(np.ptp(xs), np.ptp(ys)) + 1)
    reason = "ok"
    if cov < min_coverage_deg:
        reason = "low_arc_coverage"
    elif r > max_radius_ratio * extent:
        reason = "radius_implausible"
    elif rms > max_residual_ratio * r:
        reason = "high_residual"
    return FitResult(a, b, r, rms, len(pts), cov, sides, reason == "ok", reason, pts)


def center_border_aware(mask: np.ndarray, loss: str = "soft_l1"):
    """Convenience wrapper returning (cx, cy) or None."""
    f = fit_crater(mask, loss=loss, border_aware=True)
    return None if f is None or not np.isfinite(f.cx) else (f.cx, f.cy)
