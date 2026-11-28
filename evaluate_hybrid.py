"""Evaluate hybrid full-image + small-crater tiled YOLO instance segmentation.

Requires existing evaluate.py and evaluate_tiled.py in the same folder.
Uses the SAME trained checkpoint and validation data as the previous experiments.

Strategy:
* Retain standard full-image YOLO detections (confidence from --conf).
* Run overlapping tiles and keep only small predicted masks (diameter <= --tile-max-diameter).
* Use a separate (usually higher) --tile-conf to limit low-confidence tile false positives.
* Suppress duplicates against full-image detections and other accepted tile candidates.
* Feed the merged instance masks to the unchanged evaluate.py metrics.

This is an experiment to TEST a hypothesis, not a guaranteed improvement.
Ground-truth labels are approximate catalog crater footprints, not measured crater rims.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image

import evaluate as baseline
from evaluate_tiled import TiledYOLOAdapter


class _Boxes:
    """Minimal Ultralytics-style boxes recognized by evaluate.extract_predictions()."""

    def __init__(self, confidences: list[float]):
        self.conf = np.asarray(confidences, dtype=np.float32)
        self.cls = np.zeros(len(confidences), dtype=np.float32)

    def __len__(self):
        return len(self.conf)


def equivalent_diameter(mask_area: int) -> float:
    """Diameter (pixels) of a circle with the same visible-mask area."""
    return 2.0 * math.sqrt(float(mask_area) / math.pi)


def duplicate(a: dict, b: dict, iou_threshold: float = 0.50,
              containment_threshold: float = 0.70) -> bool:
    """Avoid duplicate masks, including offset masks from different crop scales.

    Mask IoU catches near-identical masks. An additional high containment test
    catches small nested predictions only when their centers are sufficiently
    close; distinct nearby craters should not be casually merged.
    """
    if not a["area"] or not b["area"]:
        return False
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax1, bx1), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return False
    intersection = int(np.count_nonzero(a["mask"][y0:y1, x0:x1]
                                        & b["mask"][y0:y1, x0:x1]))
    if not intersection:
        return False
    union = a["area"] + b["area"] - intersection
    if intersection / union >= iou_threshold:
        return True
    smaller_d = min(equivalent_diameter(a["area"]), equivalent_diameter(b["area"]))
    center_distance = math.hypot(a["center_x"] - b["center_x"],
                                 a["center_y"] - b["center_y"])
    return (intersection / min(a["area"], b["area"]) >= containment_threshold
            and center_distance <= max(2.0, 0.35 * smaller_d))


def combine_predictions(full: list[dict], tiled: list[dict], *,
                        tile_max_diameter: float = 24.0,
                        merge_iou: float = 0.5,
                        merge_containment: float = 0.70,
                        max_det: int = 500) -> tuple[list[dict], dict]:
    """Retain the full pass and append only selected novel tile detections.

    Favoring full-image results preserves the original detector as much as
    possible. This intentionally is NOT the same as global score-sorted NMS.
    """
    if max_det <= 0:
        raise ValueError("max_det must be positive")
    selected = list(full[:max_det])
    small = [p for p in tiled if equivalent_diameter(p["area"]) <= tile_max_diameter]
    small.sort(key=lambda p: p["confidence"], reverse=True)
    duplicate_count = 0
    added = 0
    for pred in small:
        if len(selected) >= max_det:
            break
        if any(duplicate(pred, prior, merge_iou, merge_containment)
               for prior in selected):
            duplicate_count += 1
            continue
        selected.append(pred)
        added += 1
    stats = {
        "full_candidates": len(full), "tiled_candidates": len(tiled),
        "tiled_under_size_cutoff": len(small),
        "duplicate_tiled_rejected": duplicate_count,
        "tiled_added": added,
        "final_predictions": len(selected),
        "hit_max_det_cap": int(len(selected) >= max_det),
    }
    return selected, stats


class HybridYOLOAdapter:
    """Provide predict() in the format expected by evaluate.evaluate()."""

    def __init__(self, model, *, tile_size=256, overlap=0.50,
                 tile_conf=0.25, tile_max_diameter=24.0,
                 tile_nms_iou=0.50, merge_iou=0.50,
                 merge_containment=0.70, tiled_adapter=None):
        self.model = model
        self.tile_conf = tile_conf
        self.tile_max_diameter = tile_max_diameter
        self.merge_iou = merge_iou
        self.merge_containment = merge_containment
        # Existing crop-to-global coordinate logic, with NO second full pass.
        self.tiled = tiled_adapter if tiled_adapter is not None else TiledYOLOAdapter(
            model, tile_size=tile_size, overlap=overlap,
            nms_iou=tile_nms_iou, include_full=False)
        self.stats = []

    def predict(self, source, imgsz=512, conf=0.10, max_det=500,
                device="cpu", retina_masks=True, verbose=False):
        with Image.open(source) as im:
            width, height = im.size

        start = perf_counter()
        raw_full = self.model.predict(source=str(source), imgsz=imgsz, conf=conf,
                                      max_det=max_det, device=device,
                                      retina_masks=True, verbose=False)[0]
        full = baseline.extract_predictions(raw_full, height, width)
        full_sec = perf_counter() - start

        start = perf_counter()
        raw_tiled = self.tiled.predict(source=str(source), imgsz=imgsz,
                                       conf=self.tile_conf, max_det=max_det,
                                       device=device, retina_masks=True,
                                       verbose=False)[0]
        tiled = baseline.extract_predictions(raw_tiled, height, width)
        tile_sec = perf_counter() - start

        selected, stats = combine_predictions(
            full, tiled, tile_max_diameter=self.tile_max_diameter,
            merge_iou=self.merge_iou,
            merge_containment=self.merge_containment, max_det=max_det)
        stats.update({"image": Path(source).name,
                      "full_seconds": round(full_sec, 3),
                      "tile_seconds": round(tile_sec, 3)})
        self.stats.append(stats)

        masks = (np.stack([p["mask"].astype(np.uint8) for p in selected])
                 if selected else np.empty((0, height, width), dtype=np.uint8))
        return [SimpleNamespace(
            boxes=_Boxes([p["confidence"] for p in selected]),
            masks=SimpleNamespace(data=masks) if selected else None,
        )]


def unique_output(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        suffix = 2
        while (path.parent / f"{path.name}_{suffix}").exists():
            suffix += 1
        return path.parent / f"{path.name}_{suffix}"
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=baseline.DEFAULT_DATA)
    parser.add_argument("--output", type=Path,
                        default=baseline.ROOT / "runs/crater/evaluation_hybrid_val")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.10,
                        help="Full-image confidence threshold (baseline uses 0.10)")
    parser.add_argument("--tile-conf", type=float, default=0.25,
                        help="Minimum confidence of tiled detections")
    parser.add_argument("--tile-max-diameter", type=float, default=24.0,
                        help="Largest tiled detection to add, diameter in original pixels")
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=float, default=0.50)
    parser.add_argument("--tile-nms-iou", type=float, default=0.50)
    parser.add_argument("--merge-iou", type=float, default=0.50)
    parser.add_argument("--merge-containment", type=float, default=0.70)
    parser.add_argument("--previews", type=int, default=3)
    parser.add_argument("--no-export-masks", action="store_true")
    parser.add_argument("--coco-file", type=Path)
    args = parser.parse_args()

    if not args.weights.is_file():
        parser.error(f"Weights not found: {args.weights}")
    if not 0 <= args.conf <= 1 or not 0 <= args.tile_conf <= 1:
        parser.error("--conf and --tile-conf must be between 0 and 1")
    if not 0 < args.match_iou <= 1:
        parser.error("--match-iou must be in (0,1]")
    if not 0 < args.merge_iou <= 1 or not 0 < args.merge_containment <= 1:
        parser.error("Merge thresholds must be in (0,1]")
    if not 0 < args.tile_nms_iou < 1 or not 0 <= args.overlap < 1:
        parser.error("Tile NMS must be (0,1); overlap must be [0,1)")
    if (min(args.tile_size, args.imgsz, args.max_det) <= 0
            or args.tile_max_diameter <= 0 or args.max_images < 0 or args.previews < 0):
        parser.error("Invalid size, max-images, or max-det argument")

    from ultralytics import YOLO
    device = baseline.select_device(args.device)
    model = YOLO(str(args.weights.resolve()))
    adapter = HybridYOLOAdapter(
        model, tile_size=args.tile_size, overlap=args.overlap,
        tile_conf=args.tile_conf, tile_max_diameter=args.tile_max_diameter,
        tile_nms_iou=args.tile_nms_iou, merge_iou=args.merge_iou,
        merge_containment=args.merge_containment)

    output = unique_output(args.output.resolve())
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "method": "hybrid_full_plus_small_tiles",
        "weights": str(args.weights.resolve()),
        "split": args.split,
        "full_conf": args.conf,
        "tile_conf": args.tile_conf,
        "tile_max_diameter_original_px": args.tile_max_diameter,
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "tile_nms_iou": args.tile_nms_iou,
        "merge_mask_iou": args.merge_iou,
        "merge_mask_containment": args.merge_containment,
        "imgsz": args.imgsz,
        "mask_match_iou": args.match_iou,
        "max_det_per_image": args.max_det,
        "notes": [
            "All full-image predictions are retained first; small tiled candidates supplement them.",
            "Tiled predictions are filtered by visible-mask equivalent diameter in original pixels.",
            "This analysis uses the same fixed-threshold evaluation as evaluate.py; it is not mAP.",
            "Test-set selection must follow validation-only model/threshold selection.",
        ],
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    coco_file = (args.coco_file or baseline.ROOT / "data" / "wac_sample" /
                 f"{args.split}.json")
    print(f"Hybrid: full conf={args.conf}, tile conf={args.tile_conf}, "
          f"tile cutoff={args.tile_max_diameter:g} px")
    print(f"Output: {output}")
    baseline.evaluate(
        adapter, args.data_dir.resolve(), output, split=args.split,
        max_images=args.max_images, conf=args.conf, match_iou=args.match_iou,
        imgsz=args.imgsz, device=device, max_det=args.max_det,
        export_masks=not args.no_export_masks, previews=args.previews,
        coco_file=coco_file,
    )
    if adapter.stats:
        with (output / "hybrid_candidates_by_image.csv").open(
                "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(adapter.stats[0]))
            writer.writeheader()
            writer.writerows(adapter.stats)
        print("Hybrid candidate counts: see hybrid_candidates_by_image.csv")


if __name__ == "__main__":
    main()
