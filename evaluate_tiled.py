"""Evaluate the SAME YOLO crater model with overlapping tiled inference.

Comparison experiment: keep checkpoint, validation images, confidence, matching
IoU and input size fixed; change ONLY how inference covers each image.

Uses the existing evaluate.py (place both files in the project root).

Example smoke test:
    python evaluate_tiled.py --weights runs/crater/baseline_smoke-2/weights/best.pt \
      --conf 0.10 --max-images 5 --no-export-masks

Complete evaluation:
    python evaluate_tiled.py --weights runs/crater/baseline_smoke-2/weights/best.pt \
      --conf 0.10

Method: 256x256 overlapping crops (50% overlap), evaluated at network
input size 512, plus an optional full-image pass (default on) to retain
large-crater context. Global box NMS merges duplicate predictions across
windows, and surviving masks are projected into original image coordinates.

Mask-IoU matching/size grouping uses evaluate.py. This is NOT YOLO mAP.
These are approximate catalog masks, not hand-traced crater rims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import evaluate as baseline


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, round(tile * (1.0 - overlap)))
    last = length - tile
    origins = list(range(0, last + 1, stride))
    if origins[-1] != last:
        origins.append(last)
    return origins


class _Boxes:
    """Small compatibility wrapper for evaluate.extract_predictions()."""

    def __init__(self, conf: np.ndarray, cls: np.ndarray):
        self.conf = conf
        self.cls = cls

    def __len__(self):
        return len(self.conf)


class TiledYOLOAdapter:
    """Expose model.predict() compatible with baseline.evaluate.evaluate()."""

    def __init__(self, model, tile_size: int = 256, overlap: float = 0.5,
                 nms_iou: float = 0.5, include_full: bool = True):
        self.model = model
        self.tile_size = tile_size
        self.overlap = overlap
        self.nms_iou = nms_iou
        self.include_full = include_full

    def predict(self, source, imgsz=512, conf=0.1, max_det=500,
                device="cpu", retina_masks=True, verbose=False):
        frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Cannot load image: {source}")
        height, width = frame.shape[:2]
        candidates = []

        def infer_crop(crop: np.ndarray, x0: int, y0: int) -> None:
            ch, cw = crop.shape[:2]
            result = self.model.predict(
                source=crop, imgsz=imgsz, conf=conf, max_det=max_det,
                device=device, retina_masks=True, verbose=False)[0]
            for item in baseline.extract_predictions(result, ch, cw):
                # Ignore predictions clipped by an *artificial* crop edge.
                # Overlap lets these craters be seen in another crop; full
                # image pass retains large craters. Real image edges are kept.
                m = item["mask"]
                cut = ((x0 > 0 and m[:, 0].any())
                       or (y0 > 0 and m[0, :].any())
                       or (x0 + cw < width and m[:, -1].any())
                       or (y0 + ch < height and m[-1, :].any()))
                if cut:
                    continue
                bx0, by0, bx1, by1 = item["bbox"]
                candidates.append({
                    "x": x0, "y": y0, "mask": item["mask"],
                    "box": [x0 + bx0, y0 + by0, bx1 - bx0, by1 - by0],
                    "confidence": item["confidence"],
                })

        tile = self.tile_size
        for y in tile_origins(height, tile, self.overlap):
            for x in tile_origins(width, tile, self.overlap):
                infer_crop(frame[y:min(y+tile, height), x:min(x+tile, width)], x, y)

        if self.include_full:
            infer_crop(frame, 0, 0)

        if not candidates:
            return [SimpleNamespace(
                boxes=_Boxes(np.empty(0), np.empty(0)),
                masks=None)]

        # One crater may appear in several overlapping windows. Global NMS
        # keeps the highest-confidence spatially overlapping box. This is
        # one-class NMS: all masks belong to the crater class.
        boxes = [c["box"] for c in candidates]
        scores = [c["confidence"] for c in candidates]
        raw_indices = cv2.dnn.NMSBoxes(
            bboxes=boxes, scores=scores, score_threshold=0.0,
            nms_threshold=self.nms_iou)
        indices = np.asarray(raw_indices, dtype=int).reshape(-1).tolist()
        indices = sorted(indices, key=lambda i: -scores[i])[:max_det]

        masks = []
        for i in indices:
            c = candidates[i]
            local_mask = c["mask"]
            ch, cw = local_mask.shape
            full_mask = np.zeros((height, width), dtype=np.uint8)
            full_mask[c["y"]:c["y"]+ch, c["x"]:c["x"]+cw] = local_mask
            masks.append(full_mask)

        return [SimpleNamespace(
            boxes=_Boxes(
                conf=np.asarray([scores[i] for i in indices], dtype=np.float32),
                cls=np.zeros(len(indices), dtype=np.float32)),
            masks=SimpleNamespace(data=np.stack(masks) if masks else
                                  np.empty((0, height, width), dtype=np.uint8)),
        )]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=baseline.DEFAULT_DATA)
    ap.add_argument("--output", type=Path, default=baseline.ROOT / "runs/crater/evaluation_tiled_val")
    ap.add_argument("--split", choices=("train", "val", "test"), default="val")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--match-iou", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--max-det", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.50)
    ap.add_argument("--nms-iou", type=float, default=0.50)
    ap.add_argument("--tiles-only", action="store_true", help="Skip the full-image pass")
    ap.add_argument("--previews", type=int, default=3)
    ap.add_argument("--no-export-masks", action="store_true")
    ap.add_argument("--coco-file", type=Path)
    args = ap.parse_args()
    if not args.weights.is_file():
        ap.error(f"Missing checkpoint: {args.weights}")
    if not 0 <= args.conf <= 1 or not 0 < args.match_iou <= 1:
        ap.error("Invalid confidence or mask matching IoU")
    if not 0 < args.nms_iou < 1 or not 0 <= args.overlap < 1:
        ap.error("Require 0<nms-iou<1 and 0<=overlap<1")
    if min(args.tile_size, args.imgsz, args.max_det) <= 0 or args.max_images < 0:
        ap.error("Invalid tile size, input size, max detections or max images")

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        idx = 2
        while (output.parent / f"{output.name}_{idx}").exists():
            idx += 1
        output = output.parent / f"{output.name}_{idx}"
        print(f"Output already exists; using {output}")
    output.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    device = baseline.select_device(args.device)
    model = YOLO(str(args.weights.resolve()))
    adapter = TiledYOLOAdapter(model, args.tile_size, args.overlap,
                               args.nms_iou, not args.tiles_only)
    coco_file = args.coco_file or baseline.ROOT / "data/wac_sample" / f"{args.split}.json"
    settings = {
        "method": "tiled_inference" + ("" if args.tiles_only else "_plus_full"),
        "weights": str(args.weights.resolve()), "split": args.split,
        "tile_size": args.tile_size, "overlap": args.overlap, "global_box_nms_iou": args.nms_iou,
        "input_size": args.imgsz, "confidence": args.conf,
        "match_mask_iou": args.match_iou, "max_det": args.max_det,
        "notes": "Compare against evaluate.py with same weights/split/conf/match IoU."
    }
    (output / "experiment_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Running {settings['method']} | {args.tile_size}px crops | {args.overlap:.0%} overlap")
    baseline.evaluate(
        adapter, args.data_dir.resolve(), output, split=args.split,
        max_images=args.max_images, conf=args.conf, match_iou=args.match_iou,
        imgsz=args.imgsz, device=device, max_det=args.max_det,
        export_masks=not args.no_export_masks, previews=args.previews,
        coco_file=coco_file,
    )


if __name__ == "__main__":
    main()
