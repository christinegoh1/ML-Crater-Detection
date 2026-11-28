"""Evaluate YOLO crater masks by size and tile-edge status; export masks for Member B.

Run after prepare_data.py and train.py:
    python evaluate.py --weights runs/crater/baseline_smoke/weights/best.pt --split val
    python evaluate.py --weights runs/crater/baseline_smoke/weights/best.pt --split val --max-images 5

The labels are catalog-derived approximate circular footprints, NOT traced crater rims.
This computes a fixed-threshold instance-mask matching analysis, NOT YOLO mAP.
A tile-edge-touching crater is a PROXY for partial visibility, not a guaranteed
fully observed crater center. If original COCO annotations are present, the
script also exports full polygon catalog centers (possibly outside the tile).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "wac_yolo"


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_manifest(data_dir: Path, split: str, limit: int) -> list[Path]:
    manifest = data_dir / f"{split}.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. First run prepare_data.py with --{split} N")
    paths = []
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        name = raw.strip()
        if not name:
            continue
        path = Path(name)
        path = (path if path.is_absolute() else data_dir / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing image in {manifest}: {path}")
        if path in paths:
            raise ValueError(f"Repeated image in {manifest}: {path}")
        paths.append(path)
    if not paths:
        raise ValueError(f"No images listed in {manifest}")
    return paths[:limit] if limit else paths


def polygon_to_mask(points: np.ndarray, height: int, width: int) -> np.ndarray:
    """Rasterize x,y polygon points (pixel coordinates) into a binary mask."""
    mask = np.zeros((height, width), np.uint8)
    if len(points) < 3 or not np.isfinite(points).all():
        return mask.astype(bool)
    vertices = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [vertices], color=1)
    return mask.astype(bool)


def load_yolo_objects(label_file: Path, height: int, width: int) -> list[dict]:
    if not label_file.is_file():
        raise FileNotFoundError(f"Missing crater label: {label_file}")
    objects = []
    for line_number, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
        tokens = line.split()
        if not tokens:
            continue
        if len(tokens) < 7 or len(tokens) % 2 != 1 or tokens[0] != "0":
            raise ValueError(f"Invalid YOLO instance polygon: {label_file}:{line_number}")
        coords = np.asarray([float(x) for x in tokens[1:]], dtype=float).reshape(-1, 2)
        if not np.isfinite(coords).all() or np.any(coords < 0) or np.any(coords > 1):
            raise ValueError(f"Out-of-range YOLO polygon: {label_file}:{line_number}")
        pixel_coords = coords * np.asarray([width, height])
        mask = polygon_to_mask(pixel_coords, height, width)
        if not mask.any():
            continue
        info = mask_geometry(mask)
        info.update({"id": len(objects), "mask": mask, "catalog_center_x": None,
                     "catalog_center_y": None, "catalog_diameter_px": None,
                     "source_truncated": None})
        objects.append(info)
    return objects


def mask_geometry(mask: np.ndarray) -> dict:
    yy, xx = np.nonzero(mask)
    if len(xx) == 0:
        return {"area": 0, "center_x": None, "center_y": None, "bbox": None}
    return {"area": int(len(xx)), "center_x": float(xx.mean()),
            "center_y": float(yy.mean()),
            "bbox": (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)}


def polygon_center_and_area(points: np.ndarray) -> tuple[float, float, float]:
    """Unclipped polygon centroid and absolute area, including off-image vertices."""
    x, y = points[:, 0], points[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    signed_double_area = float(cross.sum())
    if abs(signed_double_area) < 1e-10:
        return float(x.mean()), float(y.mean()), 0.0
    cx = float(np.sum((x + np.roll(x, -1)) * cross) / (3 * signed_double_area))
    cy = float(np.sum((y + np.roll(y, -1)) * cross) / (3 * signed_double_area))
    return cx, cy, abs(signed_double_area) / 2.0


def load_coco_catalog(coco_file: Path) -> dict[str, list[dict]]:
    """Optional original COCO data for more meaningful off-image crater centers."""
    if not coco_file.is_file():
        return {}
    source = json.loads(coco_file.read_text(encoding="utf-8"))
    stems = {im["id"]: Path(im["file_name"]).stem for im in source.get("images", [])}
    by_stem: dict[str, list[dict]] = defaultdict(list)
    for annotation in source.get("annotations", []):
        if annotation.get("category_id") != 1:
            continue
        segmentation = annotation.get("segmentation", [])
        if not isinstance(segmentation, list):
            continue
        parts = []
        for part in segmentation:
            if not isinstance(part, list) or len(part) < 6 or len(part) % 2:
                continue
            points = np.asarray(part, dtype=float).reshape(-1, 2)
            if np.isfinite(points).all():
                parts.append(points)
        if not parts:
            continue
        stem = stems.get(annotation.get("image_id"))
        if stem is not None:
            by_stem[stem].append({"points": max(parts, key=lambda p: polygon_center_and_area(p)[2]),
                                 "annotation_id": annotation.get("id")})
    return by_stem


def attach_catalog_info(gt: list[dict], catalog: list[dict], height: int, width: int) -> int:
    """Align original catalog polygons with YOLO labels by their source order.

    prepare_data.py preserves this ordering when it has 0 skipped polygons.
    Each alignment is verified with a raster IoU before using the catalog center.
    """
    if len(gt) != len(catalog):
        return 0
    attached = 0
    for obj, source in zip(gt, catalog):
        original = source["points"]
        raw_mask = polygon_to_mask(original, height, width)
        if mask_iou(obj, {"mask": raw_mask, **mask_geometry(raw_mask)}) < 0.90:
            continue
        cx, cy, area = polygon_center_and_area(original)
        obj["catalog_center_x"], obj["catalog_center_y"] = cx, cy
        obj["catalog_diameter_px"] = 2 * math.sqrt(area / math.pi) if area > 0 else None
        obj["source_truncated"] = bool(
            np.any(original[:, 0] < 0) or np.any(original[:, 0] >= width)
            or np.any(original[:, 1] < 0) or np.any(original[:, 1] >= height))
        attached += 1
    return attached


def touches_edge(mask: np.ndarray, margin: int = 0) -> bool:
    """Does the visible annotated mask touch the tile edge?"""
    if not mask.any():
        return False
    k = margin + 1
    return bool(mask[:k].any() or mask[-k:].any() or mask[:, :k].any() or mask[:, -k:].any())


def size_bin(diameter: float, small_px: float, large_px: float) -> str:
    if diameter < small_px:
        return "small"
    if diameter < large_px:
        return "medium"
    return "large"


def mask_iou(a: dict, b: dict) -> float:
    """Instance mask IoU using only their overlapping bounding-box region."""
    if not a["area"] or not b["area"]:
        return 0.0
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax1, bx1), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    inter = int(np.count_nonzero(a["mask"][y0:y1, x0:x1] & b["mask"][y0:y1, x0:x1]))
    return inter / (a["area"] + b["area"] - inter) if inter else 0.0


def match_instances(gt: list[dict], pred: list[dict], threshold: float) -> dict[int, tuple[int, float]]:
    """One-to-one greedy matching, sorted by mask IoU descending.

    Useful for fixed-threshold recall/center analysis; NOT an mAP calculator.
    """
    pairs = []
    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            iou = mask_iou(g, p)
            if iou >= threshold:
                pairs.append((iou, float(p.get("confidence", 1)), gi, pi))
    pairs.sort(reverse=True)
    matched_gt, matched_pred, assignments = set(), set(), {}
    for iou, _, gi, pi in pairs:
        if gi not in matched_gt and pi not in matched_pred:
            assignments[gi] = (pi, float(iou))
            matched_gt.add(gi)
            matched_pred.add(pi)
    return assignments


def extract_predictions(result: Any, height: int, width: int) -> list[dict]:
    boxes, masks = result.boxes, result.masks
    if boxes is None or len(boxes) == 0:
        return []
    if masks is None:
        raise ValueError("Model returned boxes without segmentation masks. Did you load a -seg checkpoint?")
    data = masks.data.detach().cpu().numpy() if hasattr(masks.data, "detach") else np.asarray(masks.data)
    conf = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
    classes = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)
    if len(data) != len(conf):
        raise ValueError("Prediction has different counts of boxes and instance masks")
    predictions = []
    for idx, (m, probability, class_id) in enumerate(zip(data, conf, classes)):
        if int(class_id) != 0:
            continue
        if m.shape != (height, width):
            m = cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        mask = m > 0.5
        if not mask.any():
            continue
        info = mask_geometry(mask)
        info.update({"id": idx, "confidence": float(probability), "mask": mask})
        predictions.append(info)
    return predictions


def save_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_or_none(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 3) if values else None


def save_preview(image: Path, gt: list[dict], pred: list[dict], matches: dict,
                 output: Path) -> None:
    """Ground truth in cyan; matched predictions in green; unmatched in orange."""
    with Image.open(image) as im:
        frame = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
    for item in gt:
        contours, _ = cv2.findContours(item["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (255, 255, 0), 1)
    matched_pi = {pi for pi, _ in matches.values()}
    for pi, item in enumerate(pred):
        contours, _ = cv2.findContours(item["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        color = (0, 200, 0) if pi in matched_pi else (0, 140, 255)
        cv2.drawContours(frame, contours, -1, color, 1)
    cv2.putText(frame, "GT: cyan | matched: green | other: orange", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "GT: cyan | matched: green | other: orange", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(output), frame)


def save_recall_plots(rows: list[dict], output_dir: Path) -> None:
    """Report-ready recall plots (one chart per experimental comparison)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"size": "size", "edge": "edge", "catalog_truncation": "catalog_truncation"}
    for group_type, filename_part in names.items():
        group = [r for r in rows if r["group_type"] == group_type]
        if not group:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([r["group"] for r in group],
               [r["recall"] if r["recall"] is not None else 0 for r in group])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Crater instance recall (mask IoU threshold)")
        ax.set_title("Crater recall by " + group_type.replace("_", " "))
        for i, r in enumerate(group):
            height = r["recall"] if r["recall"] is not None else 0
            ax.text(i, min(0.96, height + 0.03), f"{r['matched_gt']}/{r['total_gt']}",
                    ha="center", fontsize=10)
        fig.tight_layout()
        fig.savefig(output_dir / f"recall_by_{filename_part}.png", dpi=170)
        plt.close(fig)


def evaluate(model: Any, data_dir: Path, output_dir: Path, *, split: str = "val",
             max_images: int = 0, conf: float = 0.25, match_iou: float = 0.50,
             imgsz: int = 512, device: str = "cpu", max_det: int = 500,
             small_px: float = 16, large_px: float = 48, edge_margin: int = 0,
             export_masks: bool = True, previews: int = 3,
             coco_file: Path | None = None) -> dict:
    paths = read_manifest(data_dir, split, max_images)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = output_dir / "predicted_masks"
    preview_dir = output_dir / "previews"
    if export_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)
    if previews:
        preview_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_coco_catalog(coco_file) if coco_file is not None else {}
    if coco_file is not None and not catalog:
        print(f"Note: No original COCO source found at {coco_file}; using visible-mask centers only.")

    gt_rows, pred_rows, image_rows = [], [], []
    attached_total = 0
    for index, image in enumerate(paths, 1):
        with Image.open(image) as im:
            width, height = im.size
        labels = data_dir / "labels" / split / f"{image.stem}.txt"
        gt = load_yolo_objects(labels, height, width)
        attached_total += attach_catalog_info(gt, catalog.get(image.stem, []), height, width)
        for item in gt:
            item["diameter_visible_px"] = 2 * math.sqrt(item["area"] / math.pi)
            diameter = item["catalog_diameter_px"] or item["diameter_visible_px"]
            item["diameter_used_px"] = diameter
            item["size_bin"] = size_bin(diameter, small_px, large_px)
            item["edge_touching"] = touches_edge(item["mask"], edge_margin)
        result = model.predict(source=str(image), imgsz=imgsz, conf=conf, max_det=max_det,
                               device=device, retina_masks=True, verbose=False)[0]
        pred = extract_predictions(result, height, width)
        assignments = match_instances(gt, pred, match_iou)
        inverse = {pi: (gi, iou) for gi, (pi, iou) in assignments.items()}

        for gi, g in enumerate(gt):
            matched = assignments.get(gi)
            p = pred[matched[0]] if matched else None
            gt_rows.append({
                "image": image.name, "gt_id": gi, "size_bin": g["size_bin"],
                "diameter_px": round(g["diameter_used_px"], 3),
                "diameter_basis": "full_catalog_polygon" if g["catalog_diameter_px"] else "visible_mask",
                "visible_diameter_px": round(g["diameter_visible_px"], 3),
                "edge_touching": int(g["edge_touching"]),
                "source_truncated": "" if g["source_truncated"] is None else int(g["source_truncated"]),
                "gt_visible_center_x": round(g["center_x"], 3),
                "gt_visible_center_y": round(g["center_y"], 3),
                "gt_catalog_center_x": g["catalog_center_x"],
                "gt_catalog_center_y": g["catalog_center_y"],
                "detected": int(bool(matched)),
                "matched_pred_id": "" if not matched else p["id"],
                "matched_mask_iou": "" if not matched else round(matched[1], 4),
                "pred_center_x": "" if p is None else round(p["center_x"], 3),
                "pred_center_y": "" if p is None else round(p["center_y"], 3),
                "visible_center_error_px": "" if p is None else round(math.hypot(
                    p["center_x"] - g["center_x"], p["center_y"] - g["center_y"]), 3),
                "catalog_center_error_px": "" if p is None or g["catalog_center_x"] is None
                else round(math.hypot(p["center_x"] - g["catalog_center_x"],
                                      p["center_y"] - g["catalog_center_y"]), 3),
            })
        for pi, p in enumerate(pred):
            matched = inverse.get(pi)
            mask_rel = f"predicted_masks/{image.stem}__pred_{pi:04d}.png" if export_masks else ""
            if export_masks:
                Image.fromarray((p["mask"].astype(np.uint8) * 255)).save(output_dir / mask_rel)
            pred_rows.append({
                "image": image.name, "pred_id": p["id"], "confidence": round(p["confidence"], 5),
                "center_x": round(p["center_x"], 3), "center_y": round(p["center_y"], 3),
                "area_px": p["area"], "mask_file": mask_rel,
                "matched_gt_id": "" if matched is None else matched[0],
                "mask_iou": "" if matched is None else round(matched[1], 4),
            })
        image_rows.append({"image": image.name, "ground_truth": len(gt),
                           "predictions": len(pred), "matched": len(assignments),
                           "recall": round(len(assignments) / len(gt), 4) if gt else None})
        if index <= previews:
            save_preview(image, gt, pred, assignments, preview_dir / f"preview_{index:02d}.png")
        print(f"[{index}/{len(paths)}] {image.name}: GT={len(gt)}, predicted={len(pred)}, "
              f"matched={len(assignments)}")

    group_rows = []
    groups = [("size", ("small", "medium", "large")),
              ("edge", ("interior", "edge_touching"))]
    if attached_total:
        groups.append(("catalog_truncation", ("complete", "truncated")))
    for grouping, labels in groups:
        for name in labels:
            if grouping == "size":
                group = [r for r in gt_rows if r["size_bin"] == name]
            elif grouping == "edge":
                group = [r for r in gt_rows if r["edge_touching"] == int(name == "edge_touching")]
            else:
                group = [r for r in gt_rows if r["source_truncated"] != ""
                         and r["source_truncated"] == int(name == "truncated")]
            detected = [r for r in group if r["detected"]]
            group_rows.append({
                "group_type": grouping, "group": name, "total_gt": len(group),
                "matched_gt": len(detected),
                "recall": round(len(detected) / len(group), 4) if group else None,
                "mean_mask_iou_matched": mean_or_none([r["matched_mask_iou"] for r in detected]),
                "mean_visible_center_error_px_matched": mean_or_none(
                    [r["visible_center_error_px"] for r in detected]),
                "mean_catalog_center_error_px_matched": mean_or_none(
                    [r["catalog_center_error_px"] for r in detected
                     if r["catalog_center_error_px"] != ""]),
            })
    matches = sum(r["detected"] for r in gt_rows)
    summary = {
        "split": split, "images_evaluated": len(paths), "ground_truth_instances": len(gt_rows),
        "predicted_instances": len(pred_rows), "matched_instances": matches,
        "false_positives": len(pred_rows) - matches,
        "false_negatives": len(gt_rows) - matches,
        "precision_at_fixed_threshold": round(matches / len(pred_rows), 4) if pred_rows else None,
        "recall_at_fixed_threshold": round(matches / len(gt_rows), 4) if gt_rows else None,
        "confidence_threshold": conf, "mask_match_iou_threshold": match_iou,
        "size_bins_px": {"small": f"< {small_px}", "medium": f"[{small_px}, {large_px})",
                         "large": f">= {large_px}"},
        "edge_margin_px": edge_margin, "catalog_centers_attached": attached_total,
        "notes": ["Fixed-threshold one-to-one mask matching; not mAP.",
                  "Edge-touching is a proxy for boundary truncation.",
                  "YOLO labels derive from approximate catalog circles, not hand-traced rims.",
                  "Catalog centers, when available, may be outside the image for truncated craters.",
                  "Center errors are reported only for successfully matched objects."],
    }
    save_csv(output_dir / "per_crater.csv", gt_rows, [
        "image", "gt_id", "size_bin", "diameter_px", "diameter_basis", "visible_diameter_px",
        "edge_touching", "source_truncated", "gt_visible_center_x", "gt_visible_center_y",
        "gt_catalog_center_x", "gt_catalog_center_y", "detected", "matched_pred_id",
        "matched_mask_iou", "pred_center_x", "pred_center_y", "visible_center_error_px",
        "catalog_center_error_px"])
    save_csv(output_dir / "predictions.csv", pred_rows, [
        "image", "pred_id", "confidence", "center_x", "center_y", "area_px",
        "mask_file", "matched_gt_id", "mask_iou"])
    save_csv(output_dir / "metrics_by_group.csv", group_rows, [
        "group_type", "group", "total_gt", "matched_gt", "recall", "mean_mask_iou_matched",
        "mean_visible_center_error_px_matched", "mean_catalog_center_error_px_matched"])
    save_csv(output_dir / "metrics_by_image.csv", image_rows,
             ["image", "ground_truth", "predictions", "matched", "recall"])
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_recall_plots(group_rows, output_dir)
    print("\nEvaluation finished:", output_dir)
    print(f"Matched {matches}/{len(gt_rows)} labeled craters; "
          f"precision={summary['precision_at_fixed_threshold']}, "
          f"recall={summary['recall_at_fixed_threshold']}")
    for r in group_rows:
        print(f"  {r['group_type']:>4}/{r['group']:<14}: "
              f"{r['matched_gt']}/{r['total_gt']} recall={r['recall']}")
    print("Member B: see predictions.csv (mask paths/centers), per_crater.csv (references), "
          "and predicted_masks/.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True,
                        help="Path to best.pt from your 30-epoch run (do not use the smoke-test weights)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/crater/evaluation_val")
    parser.add_argument("--split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--max-images", type=int, default=0,
                        help="0 uses every image listed in the prepared split manifest")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--small-px", type=float, default=16)
    parser.add_argument("--large-px", type=float, default=48)
    parser.add_argument("--edge-margin", type=int, default=0,
                        help="0 means actual mask touches tile edge; larger = near-edge proxy")
    parser.add_argument("--previews", type=int, default=3)
    parser.add_argument("--no-export-masks", action="store_true")
    parser.add_argument("--coco-file", type=Path,
                        help="Original split COCO JSON for full catalog centers; auto-detected if omitted")
    args = parser.parse_args()
    if not (0 <= args.conf <= 1 and 0 < args.match_iou <= 1):
        parser.error("--conf must be 0..1 and --match-iou must be (0,1]")
    if (args.max_images < 0 or args.imgsz <= 0 or args.max_det <= 0 or args.previews < 0
            or args.edge_margin < 0 or args.small_px <= 0 or args.large_px <= args.small_px):
        parser.error("Invalid image/size/edge parameter")
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        # Avoid silently mixing stale mask files or old CSVs with a new run.
        suffix = 2
        while (output_dir.parent / f"{output_dir.name}_{suffix}").exists():
            suffix += 1
        output_dir = output_dir.parent / f"{output_dir.name}_{suffix}"
        print(f"Output already existed; writing a new run to {output_dir}")
    coco_file = args.coco_file
    if coco_file is None:
        coco_file = ROOT / "data" / "wac_sample" / f"{args.split}.json"
    from ultralytics import YOLO
    device = select_device(args.device)
    print(f"Model: {weights}\nSplit: {args.split} | device: {device} | "
          f"conf: {args.conf} | match IoU: {args.match_iou}")
    model = YOLO(str(weights))
    evaluate(model, data_dir, output_dir, split=args.split, max_images=args.max_images,
             conf=args.conf, match_iou=args.match_iou, imgsz=args.imgsz,
             device=device, max_det=args.max_det, small_px=args.small_px,
             large_px=args.large_px, edge_margin=args.edge_margin,
             export_masks=not args.no_export_masks, previews=args.previews,
             coco_file=coco_file)


if __name__ == "__main__":
    main()
