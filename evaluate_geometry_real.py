"""E4 + E5 on real YOLO predictions: crater-center error of every estimator on matched predicted masks.

Usage:
    python evaluate_geometry_real.py --run runs/crater/evaluation_val_2 --out results/geometry/real_val
    (later, once test masks exist)
    python evaluate_geometry_real.py --run <test run dir> --out results/geometry/real_test \
        --threshold <spread_over_r value frozen from validation>

Inputs (written by evaluate.py): per_crater.csv, predictions.csv, predicted_masks/*.png
Truth: catalog circle center (full crater, possibly outside the tile) = gt_catalog_center_{x,y}.
Only predictions matched to a labelled crater at IoU >= 0.5 are scored.

Also runs a control, "GT circle": the catalog circle clipped by the tile frame, passed through
the same estimators. It isolates FITTING error from SEGMENTATION error.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from geometry.border_refinement import clipped_sides, fit_crater
from geometry.centroid_baselines import bbox_center, circle_fit_all, ellipse_fit_all, mask_centroid
from geometry.region_refinement import region_fit
from geometry.uncertainty import bootstrap_spread

METHODS = ["A1 bbox midpoint", "A2 mask centroid", "B circle (all pts)",
           "C ellipse (all pts)", "D border-aware LS", "E border-aware robust",
           "E0 robust, frame-edge filter only", "F region fit (clip-aware)"]


def gt_circle_mask(cx, cy, r, shape=(512, 512)):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (int(round(cx * 16)), int(round(cy * 16))), int(round(r * 16)), 255, -1, shift=4)
    return m


def score_mask(mask, tx, ty, r_true, seed=0, n_boot=30):
    """All six estimators + reliability features on one mask. Returns a dict of columns."""
    rec = {}
    c = {"A1 bbox midpoint": bbox_center(mask), "A2 mask centroid": mask_centroid(mask)}
    b = circle_fit_all(mask)
    c["B circle (all pts)"] = None if b is None else b[:2]
    e = ellipse_fit_all(mask)
    c["C ellipse (all pts)"] = None if e is None else e[:2]
    fits = {}
    for name, loss, sf in (("D border-aware LS", "linear", True), ("E border-aware robust", "soft_l1", True),
                           ("E0 robust, frame-edge filter only", "soft_l1", False)):
        f = fit_crater(mask, loss=loss, straight_filter=sf)
        fits[name] = f
        c[name] = None if f is None or not np.isfinite(f.cx) else (f.cx, f.cy)
    rf = region_fit(mask)
    c["F region fit (clip-aware)"] = None if rf is None else (rf["cx"], rf["cy"])
    rec["F_iou"] = np.nan if rf is None else rf["iou"]
    rec["F_sigma_c"] = np.nan if rf is None else rf["sigma_c"]
    rec["F_r"] = np.nan if rf is None else rf["r"]
    for m in METHODS:
        rec[f"err_{m}"] = np.nan if c[m] is None else float(np.hypot(c[m][0] - tx, c[m][1] - ty))
    f = fits["E border-aware robust"]
    rec["accepted_geom"] = bool(f is not None and f.accepted)
    rec["reason"] = "empty" if f is None else f.reason
    rec["coverage_deg"] = np.nan if f is None else f.coverage_deg
    rec["fit_r"] = np.nan if f is None else f.r
    rec["rms_over_r"] = np.nan if f is None or not np.isfinite(f.r) else f.residual_rms / max(f.r, 1.0)
    rec["spread_over_r"] = (bootstrap_spread(f, n_boot=n_boot, seed=seed)
                            if f is not None and np.isfinite(f.r) else np.inf)
    rec["clipped"] = bool(clipped_sides(mask))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/crater/evaluation_val_2")
    ap.add_argument("--out", default="results/geometry/real_val")
    ap.add_argument("--threshold", type=float, default=None,
                    help="frozen spread_over_r threshold (from validation); if set, retention is reported")
    ap.add_argument("--min_iou", type=float, default=0.5)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    gt = pd.read_csv(run / "per_crater.csv")
    pr = pd.read_csv(run / "predictions.csv").set_index(["image", "pred_id"])
    gt = gt[(gt.detected == 1) & gt.matched_pred_id.notna() & gt.gt_catalog_center_x.notna()
            & (gt.matched_mask_iou >= a.min_iou)]
    print(f"{len(gt)} matched craters with catalog centers in {gt.image.nunique()} images")

    rows = []
    for i, g in enumerate(gt.itertuples(index=False)):
        p = pr.loc[(g.image, int(g.matched_pred_id))]
        mask = np.array(Image.open(run / p.mask_file)) > 0
        r_true = g.diameter_px / 2.0
        rec = dict(image=g.image, gt_id=g.gt_id, pred_id=int(g.matched_pred_id), size_bin=g.size_bin,
                   edge_touching_gt=int(g.edge_touching), source_truncated=g.source_truncated,
                   true_r=r_true, mask_iou=g.matched_mask_iou, confidence=p.confidence)
        rec.update(score_mask(mask.astype(np.uint8) * 255, g.gt_catalog_center_x, g.gt_catalog_center_y,
                              r_true, seed=i))
        # Control: perfect circular mask at the catalog position, clipped by the tile.
        ctrl = score_mask(gt_circle_mask(g.gt_catalog_center_x, g.gt_catalog_center_y, r_true, mask.shape),
                          g.gt_catalog_center_x, g.gt_catalog_center_y, r_true, seed=i, n_boot=0)
        for m in METHODS:
            rec[f"ctrl_err_{m}"] = ctrl[f"err_{m}"]
        rec["ctrl_accepted"] = ctrl["accepted_geom"]
        rows.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(gt)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_crater_geometry.csv", index=False)

    summ = {"n_matched": int(len(df)), "n_images": int(df.image.nunique()),
            "n_clipped_masks": int(df.clipped.sum())}
    for grp_name, mask_ in (("all", np.ones(len(df), bool)), ("interior", ~df.clipped.values),
                            ("clipped", df.clipped.values)):
        sub = df[mask_]
        summ[grp_name] = {"n": int(len(sub))}
        for m in METHODS:
            e = sub[f"err_{m}"].dropna()
            summ[grp_name][m] = dict(median=float(e.median()) if len(e) else None,
                                     mean=float(e.mean()) if len(e) else None,
                                     rms=float(np.sqrt((e ** 2).mean())) if len(e) else None)
        summ[grp_name]["accept_rate_geom"] = float(sub.accepted_geom.mean()) if len(sub) else None
    if a.threshold is not None:
        ok = df.accepted_geom & (df.spread_over_r <= a.threshold)
        summ["frozen_threshold_spread_over_r"] = a.threshold
        summ["retained_fraction"] = float(ok.mean())
        summ["retained_median_err_E"] = float(df.loc[ok, "err_E border-aware robust"].median())
        summ["clipped_retained_fraction"] = float(ok[df.clipped].mean()) if df.clipped.any() else None
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in ("n_matched", "n_clipped_masks")}))


if __name__ == "__main__":
    main()
