"""E1-E3 (+ synthetic E5): controlled geometry experiments on synthetic clipped craters.

Usage: python run_geometry_experiments.py --n 300 --seed 0 --out geometry_results

Methods (same masks, same seeds for every method):
    A1 bbox midpoint | A2 mask centroid | B circle (all pts) | C ellipse (all pts)
    D border-aware circle (linear LS) | E border-aware circle (robust soft-L1)
    F clip-aware region fit (disk clipped by the frame, fitted to all visible pixels)

Outputs CSVs: e1_e2_clean.csv, e3_noisy.csv, e5_synthetic_reliability.csv, timing.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from geometry.border_refinement import fit_crater
from geometry.centroid_baselines import bbox_center, circle_fit_all, ellipse_fit_all, mask_centroid
from geometry.region_refinement import region_fit
from geometry.synthetic_craters import make_clipped_crater
from geometry.uncertainty import bootstrap_spread

FRACTIONS = (1.0, 0.9, 0.75, 0.5, 0.25)
METHODS = ["A1 bbox midpoint", "A2 mask centroid", "B circle (all pts)",
           "C ellipse (all pts)", "D border-aware LS", "E border-aware robust",
           "F region fit (clip-aware)"]


def estimate_all(mask) -> dict:
    """Center from every method. Value None => method failed; D/E also return the fit."""
    out = {}
    out["A1 bbox midpoint"] = (bbox_center(mask), True, "ok")
    out["A2 mask centroid"] = (mask_centroid(mask), True, "ok")
    c = circle_fit_all(mask)
    out["B circle (all pts)"] = ((c[0], c[1]) if c else None, c is not None, "ok" if c else "fit_failed")
    e = ellipse_fit_all(mask)
    out["C ellipse (all pts)"] = ((e[0], e[1]) if e else None, e is not None, "ok" if e else "fit_failed")
    for name, loss in (("D border-aware LS", "linear"), ("E border-aware robust", "soft_l1")):
        f = fit_crater(mask, loss=loss, border_aware=True)
        ok = f is not None and f.accepted
        out[name] = (None if f is None or not np.isfinite(f.cx) else (f.cx, f.cy), ok,
                     "empty" if f is None else f.reason)
    rf = region_fit(mask)
    out["F region fit (clip-aware)"] = (None if rf is None else (rf["cx"], rf["cy"]), rf is not None,
                                        "empty" if rf is None else "ok")
    return out


def run_block(rng, n, fraction, noise, axis_ratio_range, tag, extra=None):
    rows = []
    for i in range(n):
        s = make_clipped_crater(rng, fraction, noise=noise, axis_ratio_range=axis_ratio_range)
        est = estimate_all(s.mask)
        for m, (c, ok, reason) in est.items():
            err = np.nan if c is None else float(np.hypot(c[0] - s.true_center[0], c[1] - s.true_center[1]))
            rows.append(dict(block=tag, idx=i, method=m, target_fraction=fraction,
                             visible_fraction=s.visible_fraction, noise=noise, side=s.side,
                             true_r=s.true_radius, err_px=err, err_over_r=err / s.true_radius,
                             accepted=bool(ok), reason=reason))
    return rows


def synthetic_reliability(rng, n, noise):
    """E5 (synthetic): refit-spread reliability score for the robust border-aware fit."""
    rows = []
    for i in range(n):
        fr = float(rng.choice([0.9, 0.75, 0.5, 0.35, 0.25, 0.15]))
        s = make_clipped_crater(rng, fr, noise=noise, axis_ratio_range=(1.0, 1.0))
        f = fit_crater(s.mask, loss="soft_l1")
        if f is None or not np.isfinite(f.cx):
            continue
        err = float(np.hypot(f.cx - s.true_center[0], f.cy - s.true_center[1]))
        rows.append(dict(idx=i, target_fraction=fr, true_r=s.true_radius, err_px=err,
                         err_over_r=err / s.true_radius, geom_ok=f.accepted, reason=f.reason,
                         coverage_deg=f.coverage_deg, rms_over_r=f.residual_rms / max(f.r, 1),
                         spread_over_r=bootstrap_spread(f, seed=i)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="craters per visible-fraction cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="geometry_results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # E1 + E2: clean circles and mild ellipses (axis ratio 0.85-1.0), five visible fractions.
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    rows = []
    for fr in FRACTIONS:
        rows += run_block(rng, a.n, fr, 0.0, (1.0, 1.0), "E1E2_circle")
        rows += run_block(rng, a.n, fr, 0.0, (0.85, 1.0), "E1E2_ellipse")
    df = pd.DataFrame(rows)
    df.to_csv(out / "e1_e2_clean.csv", index=False)
    n_fits = len(df) // len(METHODS)
    print(f"E1/E2 done: {n_fits} craters x {len(METHODS)} methods in {time.time() - t0:.1f}s")

    # E3: circles with noisy rims and missing rim segments, three noise levels, three clipped fractions.
    rng = np.random.default_rng(a.seed + 1)
    rows = []
    for noise in (0.5, 1.0, 2.0):
        for fr in (0.75, 0.5, 0.25):
            rows += run_block(rng, max(100, a.n // 2), fr, noise, (1.0, 1.0), "E3_circle")
    pd.DataFrame(rows).to_csv(out / "e3_noisy.csv", index=False)
    print("E3 done")

    # Synthetic reliability (E5, synthetic part).
    rng = np.random.default_rng(a.seed + 2)
    rel = synthetic_reliability(rng, 4 * a.n, noise=1.0)
    rel.to_csv(out / "e5_synthetic_reliability.csv", index=False)
    print("E5 synthetic done", len(rel))

    # Efficiency: mean per-crater fit time (ms), single-threaded, 50 clipped craters.
    rng = np.random.default_rng(a.seed + 3)
    masks = [make_clipped_crater(rng, 0.5, noise=1.0).mask for _ in range(50)]
    timing = {}
    for name, fn in (("mask_centroid", mask_centroid),
                     ("circle_all", circle_fit_all),
                     ("ellipse_all", ellipse_fit_all),
                     ("border_aware_robust", lambda m: fit_crater(m, loss="soft_l1"))):
        t = time.perf_counter()
        for m in masks:
            fn(m)
        timing[name + "_ms"] = (time.perf_counter() - t) / len(masks) * 1000
    t = time.perf_counter()
    for m in masks:
        bootstrap_spread(fit_crater(m, loss="soft_l1"), n_boot=30)
    timing["fit_plus_30_boot_ms"] = (time.perf_counter() - t) / len(masks) * 1000
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
