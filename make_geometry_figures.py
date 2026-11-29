"""Figures A-E (+ the fitting-vs-segmentation figure) for the geometry study.

Usage: python make_geometry_figures.py --geo results/geometry --real results/geometry/real_val \
           --run runs/crater/evaluation_val_2
Writes PNGs and a few summary CSV/JSON files into <geo>/figures/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from geometry.border_refinement import fit_crater
from geometry.centroid_baselines import largest_contour, mask_centroid
from geometry.region_refinement import region_fit
from geometry.synthetic_craters import make_clipped_crater
from geometry.uncertainty import error_vs_retention, select_threshold

# Fixed categorical order from the validated default palette (blue, orange, aqua, yellow, magenta, green, violet).
# Deck palette: ours in UT burnt orange / teal-blue; baselines neutral (distinguished by dash, marker, label).
COL = {"E border-aware robust": "#BF5700", "F region fit (clip-aware)": "#005F86",
       "B circle (all pts)": "#7F8C95", "C ellipse (all pts)": "#A9B4BB",
       "A2 mask centroid": "#333F48", "D border-aware LS": "#E08A3C", "A1 bbox midpoint": "#C5CDD2"}
SHORT = {"E border-aware robust": "Ours: border-aware (rim fit)", "F region fit (clip-aware)": "Ours: region fit",
         "B circle (all pts)": "Circle fit, all points", "C ellipse (all pts)": "Ellipse fit, all points",
         "A2 mask centroid": "Mask centroid", "D border-aware LS": "Border-aware, linear LS",
         "A1 bbox midpoint": "Box midpoint"}
OURS = {"E border-aware robust", "F region fit (clip-aware)", "D border-aware LS"}
INK, GRID = "#191919", "#e6e6e6"


def style():
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                         "axes.edgecolor": "#999999", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def usable(df):
    """Baselines always count; border-aware / region fits count only when accepted."""
    return df[df.accepted | df.method.str[0].isin(list("ABC"))]


def fig_a(geo, fig_dir):
    """A. Error vs visible area fraction (clean synthetic circles)."""
    d = usable(pd.read_csv(geo / "e1_e2_clean.csv"))
    d = d[d.block == "E1E2_circle"]
    show = ["A2 mask centroid", "B circle (all pts)", "C ellipse (all pts)",
            "E border-aware robust", "F region fit (clip-aware)"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    fr = sorted(d.target_fraction.unique())
    for m in show:
        g = d[d.method == m].groupby("target_fraction").err_px.median().reindex(fr)
        q1 = d[d.method == m].groupby("target_fraction").err_px.quantile(.25).reindex(fr)
        q3 = d[d.method == m].groupby("target_fraction").err_px.quantile(.75).reindex(fr)
        ours = m in OURS
        ax.plot([f * 100 for f in fr], np.maximum(g, 0.03), "-o" if ours else "--s", color=COL[m],
                lw=3 if ours else 2, ms=8, label=SHORT[m], zorder=3 if ours else 2)
        if ours:
            ax.fill_between([f * 100 for f in fr], np.maximum(q1, 0.03), np.maximum(q3, 0.03),
                            color=COL[m], alpha=.12, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(105, 20)
    ax.set_xlabel("Visible fraction of crater (%)")
    ax.set_ylabel("Center error, median (px, log scale)")
    ax.set_title("Clean synthetic craters: error vs. how much of the crater is visible", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "A_error_vs_visible_fraction.png", dpi=200)
    plt.close(fig)


def fig_e2_table(geo, fig_dir):
    d = usable(pd.read_csv(geo / "e1_e2_clean.csv"))
    rows = []
    for blk in ("E1E2_circle", "E1E2_ellipse"):
        t = d[d.block == blk].pivot_table(index="method", columns="target_fraction", values="err_px", aggfunc="median")
        t.insert(0, "shape", blk.split("_")[1])
        rows.append(t.reset_index())
    pd.concat(rows).round(3).to_csv(fig_dir / "E2_ablation_median_error_px.csv", index=False)
    rej = pd.read_csv(geo / "e1_e2_clean.csv")
    rej = rej[rej.method.str[0].isin(list("DEF"))].groupby(["block", "method", "target_fraction"]).accepted.mean()
    rej.round(3).to_csv(fig_dir / "E2_acceptance_rate.csv")


def fig_e3(geo, fig_dir):
    """E3: noisy rims. Median error by noise level at 50% visible + acceptance."""
    e = pd.read_csv(geo / "e3_noisy.csv")
    u = usable(e)
    show = ["A2 mask centroid", "B circle (all pts)", "D border-aware LS", "E border-aware robust",
            "F region fit (clip-aware)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    ax = axes[0]
    for m in show:
        g = u[(u.method == m) & (u.target_fraction == 0.5)].groupby("noise").err_px.median()
        ours = m in OURS
        ax.plot(g.index, g.values, "-o" if ours else "--s", color=COL[m], lw=3 if ours else 2, ms=8, label=SHORT[m])
    ax.set_yscale("log")
    ax.set_xlabel("Rim noise level (jitter + missing rim segments)")
    ax.set_ylabel("Median center error (px, log)")
    ax.set_title("50% visible, noisy rims", loc="left")
    ax.legend(fontsize=11, loc="upper left")
    ax = axes[1]
    a = e[e.method == "E border-aware robust"].groupby(["noise", "target_fraction"]).accepted.mean().unstack()
    for fr, mk in zip(a.columns, ("o", "s", "^")):
        ax.plot(a.index, a[fr] * 100, "-" + mk, lw=2.5, ms=8, label=f"{int(fr * 100)}% visible")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Rim noise level")
    ax.set_ylabel("Fits accepted (%)")
    ax.set_title("Principled rejection rises with noise", loc="left")
    ax.legend(fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "E3_noisy_rims.png", dpi=200)
    plt.close(fig)
    (u[u.target_fraction.isin([.25, .5, .75])].pivot_table(index="method", columns=["noise", "target_fraction"],
                                                            values="err_px", aggfunc="median").round(2)
     .to_csv(fig_dir / "E3_median_error_px.csv"))


def synthetic_retention(geo):
    r = pd.read_csv(geo / "e5_synthetic_reliability.csv")
    r = r[np.isfinite(r.spread_over_r) & r.geom_ok].reset_index(drop=True)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(r))
    cal, test = r.iloc[idx[: len(r) // 2]], r.iloc[idx[len(r) // 2:]]
    thr = select_threshold(cal.spread_over_r.values, cal.err_px.values, keep_fraction=0.8)
    kept = test[test.spread_over_r <= thr]
    summ = dict(n_cal=len(cal), n_test=len(test), threshold_spread_over_r=thr,
                retained_fraction=len(kept) / len(test),
                median_err_all=float(test.err_px.median()), median_err_retained=float(kept.err_px.median()),
                mean_err_all=float(test.err_px.mean()), mean_err_retained=float(kept.err_px.mean()),
                spearman_spread_err=float(test[["spread_over_r", "err_px"]].corr("spearman").iloc[0, 1]))
    return r, test, summ


def fig_c(geo, real_df, fig_dir):
    """C. Error vs landmark retention: synthetic (reliability works) and real (does not)."""
    _, test, summ = synthetic_retention(geo)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    ax = axes[0]
    k, med, _ = error_vs_retention(test.spread_over_r.values, test.err_px.values)
    ax.plot(k * 100, med, "-o", color=COL["E border-aware robust"], lw=3, ms=5, label="Keep most stable fits first")
    kc, medc, _ = error_vs_retention(-test.coverage_deg.values, test.err_px.values)
    ax.plot(kc * 100, medc, "--s", color=COL["B circle (all pts)"], lw=2, ms=5, label="Order by arc coverage")
    ax.axhline(test.err_px.median(), color="#888888", ls=":", lw=2, label="Keep everything")
    ax.set_xlabel("Craters retained (%)")
    ax.set_ylabel("Median center error (px)")
    ax.set_title("Synthetic: stability predicts error", loc="left")
    ax.legend(fontsize=11)
    ax = axes[1]
    c = real_df[real_df.clipped & real_df.accepted_geom & np.isfinite(real_df.spread_over_r)]
    k, med, _ = error_vs_retention(c.spread_over_r.values, c["err_E border-aware robust"].values)
    ax.plot(k * 100, med, "-o", color=COL["E border-aware robust"], lw=3, ms=5, label="Ours (rim fit), stable first")
    ax.axhline(c["err_A2 mask centroid"].median(), color=COL["A2 mask centroid"], ls="--", lw=2.5,
               label="Mask centroid (same craters)")
    ax.set_xlabel("Clipped craters retained (%)")
    ax.set_ylabel("Median center error (px)")
    ax.set_title("Real YOLO masks: no gain", loc="left")
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "C_error_vs_retention.png", dpi=200)
    plt.close(fig)
    real_sp = float(c[["spread_over_r", "err_E border-aware robust"]].corr("spearman").iloc[0, 1])
    summ["real_clipped_n_accepted"] = int(len(c))
    summ["real_spearman_spread_err"] = real_sp
    (fig_dir / "E5_reliability_summary.json").write_text(json.dumps(summ, indent=2))
    return summ


def fig_d(geo, real_df, fig_dir):
    """D. Histogram of successful / failed fits."""
    s = pd.read_csv(geo / "e3_noisy.csv")
    s = s[s.method == "E border-aware robust"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    ax = axes[0]
    cnt = s.groupby("reason").size().reindex(["ok", "low_arc_coverage", "high_residual", "too_few_points",
                                              "radius_implausible", "fit_failed"]).fillna(0)
    cnt = cnt[cnt > 0]
    ax.bar(range(len(cnt)), cnt.values / cnt.sum() * 100, color=["#005F86"] + ["#A9B4BB"] * (len(cnt) - 1))
    ax.set_xticks(range(len(cnt)), [x.replace("_", "\n") for x in cnt.index], fontsize=11)
    ax.set_ylabel("Share of fits (%)")
    ax.set_title("Synthetic noisy rims (E3)", loc="left")
    ax = axes[1]
    c = real_df[real_df.clipped]
    cnt = c.reason.value_counts()
    ax.bar(range(len(cnt)), cnt.values / cnt.sum() * 100, color=["#005F86"] + ["#A9B4BB"] * (len(cnt) - 1))
    ax.set_xticks(range(len(cnt)), [x.replace("_", "\n") for x in cnt.index], fontsize=11)
    ax.set_title(f"Real clipped masks (n={len(c)})", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "D_fit_outcomes.png", dpi=200)
    plt.close(fig)


def fig_fit_vs_seg(real_df, fig_dir):
    """Key figure: same estimators on perfect circles (control) vs real YOLO masks, clipped craters only."""
    c = real_df[real_df.clipped & real_df.accepted_geom]      # same craters for every method
    ms = ["A2 mask centroid", "B circle (all pts)", "E border-aware robust", "F region fit (clip-aware)"]
    ctrl = [c[f"ctrl_err_{m}"].median() for m in ms]
    pred = [c[f"err_{m}"].dropna().median() for m in ms]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(ms))
    b1 = ax.bar(x - .2, ctrl, .38, color="#A9B4BB", label="Perfect circular masks (control)")
    b2 = ax.bar(x + .2, pred, .38, color="#BF5700", label=f"YOLO predicted masks (n={len(c)} clipped craters)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .1, f"{b.get_height():.2f}", ha="center", fontsize=12)
    ax.set_xticks(x, [SHORT[m].replace("Ours: ", "Ours:\n").replace(", all points", ",\nall points") for m in ms], fontsize=12)
    ax.set_ylabel("Median center error (px)")
    ax.set_title("Clipped craters: fitting error vs. segmentation error", loc="left")
    ax.legend(fontsize=12, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "F_fitting_vs_segmentation.png", dpi=200)
    plt.close(fig)


def overlay(ax, mask, truth, fit_xy, fit_r, centroid, title, window=None, true_r=None):
    ax.imshow(np.where(mask > 0, 0.15, 0.93), cmap="gray", vmin=0, vmax=1, extent=(-.5, mask.shape[1] - .5, mask.shape[0] - .5, -.5))
    t = np.linspace(0, 2 * np.pi, 200)
    if true_r:
        ax.plot(truth[0] + true_r * np.cos(t), truth[1] + true_r * np.sin(t), "-", color="#005F86", lw=1.6)
    ax.plot(fit_xy[0] + fit_r * np.cos(t), fit_xy[1] + fit_r * np.sin(t), "--", color="#BF5700", lw=1.6)
    ax.plot(*truth, "*", color="#005F86", ms=15, mec="white", label="True center")
    ax.plot(*centroid, "P", color="#333F48", ms=11, mec="white", label="Mask centroid")
    ax.plot(*fit_xy, "o", color="#BF5700", ms=10, mec="white", label="Ours")
    if window:
        ax.set_xlim(window[0], window[1])
        ax.set_ylim(window[3], window[2])
    ax.set_title(title, fontsize=13)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)


def fig_b(real_df, run, fig_dir, seed=3):
    """B. Overlays: synthetic clipped crater vs real clipped YOLO mask (a success and a failure)."""
    rng = np.random.default_rng(seed)
    s = make_clipped_crater(rng, 0.4, radius=30)
    f = fit_crater(s.mask, loss="soft_l1")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    pad = 60
    ys, xs = np.nonzero(s.mask)
    win = (max(-pad, xs.min() - pad), xs.max() + pad, max(-pad, ys.min() - pad), ys.max() + pad)
    ext = (-100, 356, 356, -100)
    ax = axes[0]
    big = np.zeros((456, 456), np.uint8); big[100:356, 100:356] = s.mask
    ax.imshow(np.where(s.mask > 0, 0.15, 0.93), cmap="gray", vmin=0, vmax=1, extent=(-.5, 255.5, 255.5, -.5))
    ax.set_xlim(-70, max(xs.max() + 40, 120)); ax.set_ylim(max(ys.max() + 60, 120), min(ys.min() - 60, -20))
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(s.true_center[0] + s.true_radius * np.cos(t), s.true_center[1] + s.true_radius * np.sin(t), "-", color="#005F86", lw=1.6)
    ax.plot(f.cx + f.r * np.cos(t), f.cy + f.r * np.sin(t), "--", color="#BF5700", lw=1.6)
    ax.plot(*s.true_center, "*", color="#005F86", ms=15, mec="white", label="True center")
    cm = mask_centroid(s.mask); ax.plot(*cm, "P", color="#333F48", ms=11, mec="white", label="Mask centroid")
    ax.plot(f.cx, f.cy, "o", color="#BF5700", ms=10, mec="white", label="Ours")
    e0 = np.hypot(*(np.array(cm) - s.true_center)); e1 = np.hypot(f.cx - s.true_center[0], f.cy - s.true_center[1])
    ax.set_title(f"Synthetic, 40% visible\ncentroid {e0:.1f}px  |  ours {e1:.1f}px", fontsize=13)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(loc="lower right", fontsize=10)
    c = real_df[real_df.clipped & real_df.accepted_geom].copy()
    c["gain"] = c["err_A2 mask centroid"] - c["err_E border-aware robust"]
    picks = [c.sort_values("gain", ascending=False).iloc[0], c.sort_values("gain").iloc[0]]
    labels = ["Real YOLO mask: best case", "Real YOLO mask: worst case"]
    gt = pd.read_csv(run / "per_crater.csv").set_index(["image", "gt_id"])
    pr = pd.read_csv(run / "predictions.csv").set_index(["image", "pred_id"])
    for ax, r, lab in zip(axes[1:], picks, labels):
        m = np.array(Image.open(run / pr.loc[(r["image"], r["pred_id"])].mask_file)) > 0
        G = gt.loc[(r["image"], r["gt_id"])]
        ff = fit_crater(m.astype(np.uint8) * 255, loss="soft_l1")
        ys, xs = np.nonzero(m)
        p = int(max(30, r["true_r"] * 1.1))
        overlay(ax, m, (G.gt_catalog_center_x, G.gt_catalog_center_y), (ff.cx, ff.cy), ff.r, mask_centroid(m),
                f"{lab}\ncentroid {r['err_A2 mask centroid']:.1f}px  |  ours {r['err_E border-aware robust']:.1f}px",
                window=(xs.min() - p, xs.max() + p, ys.min() - p, ys.max() + p), true_r=r["true_r"])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.025, "Black = visible mask · blue circle = true crater · orange dashed = our fitted circle",
             ha="center", fontsize=13)
    fig.savefig(fig_dir / "B_center_overlays.png", dpi=200)
    plt.close(fig)


def fig_e(real_df, run, fig_dir):
    """E. Five representative failure examples on real masks."""
    c = real_df[real_df.clipped & real_df.accepted_geom].sort_values("err_E border-aware robust", ascending=False)
    picks = [c.iloc[i] for i in (0, 1, 3, 5, 8)]
    gt = pd.read_csv(run / "per_crater.csv").set_index(["image", "gt_id"])
    pr = pd.read_csv(run / "predictions.csv").set_index(["image", "pred_id"])
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    for ax, r in zip(axes, picks):
        m = np.array(Image.open(run / pr.loc[(r["image"], r["pred_id"])].mask_file)) > 0
        G = gt.loc[(r["image"], r["gt_id"])]
        ff = fit_crater(m.astype(np.uint8) * 255)
        ys, xs = np.nonzero(m)
        p = int(max(30, r["true_r"] * 1.2))
        overlay(ax, m, (G.gt_catalog_center_x, G.gt_catalog_center_y), (ff.cx, ff.cy), ff.r, mask_centroid(m),
                f"true r={r['true_r']:.0f}px, fitted r={ff.r:.0f}px\ncentroid {r['err_A2 mask centroid']:.0f}px · ours {r['err_E border-aware robust']:.0f}px",
                window=(xs.min() - p, xs.max() + p, ys.min() - p, ys.max() + p), true_r=r["true_r"])
    axes[0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "E_failure_examples.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo", default="results/geometry")
    ap.add_argument("--real", default="results/geometry/real_val")
    ap.add_argument("--run", default="runs/crater/evaluation_val_2")
    a = ap.parse_args()
    geo, real, run = Path(a.geo), Path(a.real), Path(a.run)
    fig_dir = geo / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    style()
    real_df = pd.read_csv(real / "per_crater_geometry.csv")
    fig_a(geo, fig_dir)
    fig_e2_table(geo, fig_dir)
    fig_e3(geo, fig_dir)
    summ = fig_c(geo, real_df, fig_dir)
    fig_d(geo, real_df, fig_dir)
    fig_fit_vs_seg(real_df, fig_dir)
    fig_b(real_df, run, fig_dir)
    fig_e(real_df, run, fig_dir)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
