"""Prepare NASA-IBM SOMBench WAC lunar crater data for YOLO instance segmentation.

Source: https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-WAC-Crater-Detection

Start with the five validation images already downloaded:
    python prepare_data.py --train 0 --val 5 --offline

Prepare a small training set (downloads only selected training images):
    python prepare_data.py --train 20 --val 5

Output: data/wac_yolo/images/{train,val,test}/*.png
        data/wac_yolo/labels/{train,val,test}/*.txt
        data/wac_yolo/data.yaml

Note: These labels approximate catalog crater circles; they are not traced rims.
For TIFFs with multiple bands, the script intentionally selects band 1 to match
our exploratory visualizations. All YOLO PNGs are 8-bit grayscale.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from huggingface_hub import hf_hub_download

REPO_ID = "nasa-ibm-ai4science/Sombench-WAC-Crater-Detection"
BASE = Path(__file__).resolve().parent
DEFAULT_RAW = BASE / "data" / "wac_sample"  # existing downloaded val.json + TIFFs
DEFAULT_OUT = BASE / "data" / "wac_yolo"
SPLITS = ("train", "val", "test")


def load_annotations(raw: Path, split: str, offline: bool) -> dict:
    json_path = raw / f"{split}.json"
    if not json_path.exists():
        if offline:
            raise FileNotFoundError(f"Missing {json_path}. Remove --offline to download it.")
        print(f"Downloading {split}.json annotations (train.json is ~114 MB)...", flush=True)
        hf_hub_download(repo_id=REPO_ID, repo_type="dataset",
                        filename=f"{split}.json", local_dir=str(raw))
    return json.loads(json_path.read_text(encoding="utf-8"))


def valid_segments(annotation: dict) -> list[np.ndarray]:
    seg = annotation.get("segmentation", [])
    if not isinstance(seg, list):  # COCO RLE is not supported
        return []
    parts = []
    for flat in seg:
        if isinstance(flat, list) and len(flat) >= 6 and len(flat) % 2 == 0:
            p = np.asarray(flat, dtype=float).reshape(-1, 2)
            if np.isfinite(p).all():
                parts.append(p)
    return parts


def polygon_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))) / 2


def clip_polygon(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip an instance polygon against image rectangle (Sutherland-Hodgman)."""
    vertices = [tuple(pt) for pt in points]
    boundaries = [
        (0, 0.0, True), (0, float(width), False),
        (1, 0.0, True), (1, float(height), False),
    ]
    for axis, limit, is_min in boundaries:
        if not vertices:
            break

        def inside(p):
            return p[axis] >= limit if is_min else p[axis] <= limit

        def intersection(a, b):
            delta = b[axis] - a[axis]
            t = 0.0 if abs(delta) < 1e-12 else (limit - a[axis]) / delta
            return (a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]))

        output = []
        previous = vertices[-1]
        for current in vertices:
            p_inside, c_inside = inside(previous), inside(current)
            if c_inside:
                if not p_inside:
                    output.append(intersection(previous, current))
                output.append(current)
            elif p_inside:
                output.append(intersection(previous, current))
            previous = current
        vertices = output
    return np.asarray(vertices, dtype=float).reshape(-1, 2)


def make_yolo_labels(annotations: list[dict], width: int, height: int) -> tuple[list[str], int, int]:
    """Return one YOLO class-0 polygon row per crater instance."""
    rows, skipped, multi_part = [], 0, 0
    for annotation in annotations:
        if annotation.get("category_id") != 1:  # COCO crater category ID
            continue
        parts = valid_segments(annotation)
        if not parts:
            skipped += 1
            continue
        if len(parts) > 1:
            # YOLO's simple polygon format does not represent disjoint components.
            # This WAC dataset uses single circular polygons in normal cases.
            multi_part += 1
        clipped = [clip_polygon(p, width, height) for p in parts]
        candidates = [p for p in clipped if len(p) >= 3 and polygon_area(p) >= 1]
        if not candidates:
            skipped += 1  # e.g. crater completely outside the tile
            continue
        poly = max(candidates, key=polygon_area)
        poly[:, 0] = np.clip(poly[:, 0] / width, 0, 1)
        poly[:, 1] = np.clip(poly[:, 1] / height, 0, 1)
        coords = " ".join(f"{v:.6f}" for v in poly.ravel())
        rows.append(f"0 {coords}")
    return rows, skipped, multi_part


def normalize_to_uint8(raw_array: np.ndarray) -> np.ndarray:
    """Per-tile 2nd–98th percentile normalization used for baseline imagery."""
    values = np.asarray(raw_array, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("Image has no finite pixels")
    low, high = np.percentile(values[finite], [2, 98])
    if high <= low:
        low, high = float(np.min(values[finite])), float(np.max(values[finite]))
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    normalized = np.clip((np.where(finite, values, low) - low) / (high - low), 0, 1)
    return np.rint(normalized * 255).astype(np.uint8)


def select_images(coco: dict, split: str, count: int, seed: int, raw: Path) -> list[dict]:
    """Keep prior five validation samples to reuse images downloaded earlier."""
    anns_per_image = defaultdict(int)
    for ann in coco.get("annotations", []):
        if ann.get("category_id") == 1 and valid_segments(ann):
            anns_per_image[ann.get("image_id")] += 1
    candidates = [im for im in coco.get("images", []) if anns_per_image[im.get("id")] > 0]
    if not candidates:
        raise ValueError(f"No labeled crater images found in {split}.json")
    if count > len(candidates):
        raise ValueError(f"Requested {count} {split} images, but only {len(candidates)} available")

    selected = []
    previous = raw / f"selected_{split}.json"
    if previous.exists():
        try:
            manifest = json.loads(previous.read_text(encoding="utf-8"))
            if manifest.get("split") == split and manifest.get("source_repo") == REPO_ID:
                known = {im["id"]: im for im in candidates}
                for im in manifest.get("selected_images", []):
                    if im.get("id") in known and known[im["id"]] not in selected:
                        selected.append(known[im["id"]])
        except (ValueError, KeyError, TypeError):
            pass
    remaining = [im for im in candidates if im not in selected]
    random.Random(seed + SPLITS.index(split)).shuffle(remaining)
    return (selected + remaining)[:count]


def get_source_tif(raw: Path, image_record: dict, offline: bool) -> Path:
    source_name = image_record["file_name"]  # e.g. images/M...nc
    basename = Path(source_name).stem + ".tif"
    remote_path = f"images_tiff/{basename}"
    output = raw / remote_path
    if not output.exists():
        if offline:
            raise FileNotFoundError(f"Missing {output}. Remove --offline to download it.")
        hf_hub_download(repo_id=REPO_ID, repo_type="dataset",
                        filename=remote_path, local_dir=str(raw))
    return output


def save_preview(png_path: Path, label_path: Path, dest: Path) -> None:
    """Draw the converted (not original) YOLO polygons for a quick sanity check."""
    with Image.open(png_path) as gray:
        img = gray.convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = [float(n) for n in line.split()[1:]]
        pts = [(round(values[j] * width), round(values[j+1] * height))
               for j in range(0, len(values), 2)]
        if len(pts) >= 3:
            draw.line(pts + pts[:1], fill=(0, 255, 255), width=2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)


def prepare_split(raw: Path, out: Path, split: str, count: int, seed: int,
                  offline: bool, preview_count: int) -> dict:
    coco = load_annotations(raw, split, offline)
    selected = select_images(coco, split, count, seed, raw)
    annotations_by_image = defaultdict(list)
    for ann in coco.get("annotations", []):
        annotations_by_image[ann.get("image_id")].append(ann)
    im_dir, label_dir = out / "images" / split, out / "labels" / split
    im_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    summary = {"images": 0, "craters": 0, "skipped_annotations": 0, "multipart_approximated": 0}
    used_images = []

    for i, record in enumerate(selected, 1):
        original = Path(record["file_name"]).stem
        png_file = im_dir / f"{original}.png"
        label_file = label_dir / f"{original}.txt"
        tif_file = get_source_tif(raw, record, offline)
        if not (png_file.exists() and label_file.exists()):
            with rasterio.open(tif_file) as ds:
                if ds.count < 1:
                    raise ValueError(f"TIFF has no image bands: {tif_file}")
                # Some SOMBench WAC TIFFs have five visible channels even though
                # the dataset card describes a single channel. For our baseline,
                # use the FIRST channel for every split. This matches
                # inspect_annotations.py and yields reproducible grayscale PNGs.
                if ds.count > 1:
                    print(f"    {tif_file.name}: {ds.count} bands; using band 1 for grayscale")
                w, h = ds.width, ds.height
                expected_w, expected_h = record.get("width"), record.get("height")
                if expected_w and expected_w != w or expected_h and expected_h != h:
                    raise ValueError(f"COCO dimensions don't match TIFF for {tif_file}: "
                                     f"COCO {expected_w}x{expected_h}, TIFF {w}x{h}")
                data = ds.read(1, masked=True).astype(np.float64).filled(np.nan)
            Image.fromarray(normalize_to_uint8(data)).save(png_file)
        else:
            # Validation for already prepared files without rereading the TIFF
            with Image.open(png_file) as im:
                w, h = im.size
        rows, skipped, multipart = make_yolo_labels(
            annotations_by_image[record["id"]], w, h)
        label_file.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        used_images.append(png_file)
        summary["images"] += 1
        summary["craters"] += len(rows)
        summary["skipped_annotations"] += skipped
        summary["multipart_approximated"] += multipart
        if i <= preview_count:
            save_preview(png_file, label_file,
                         out / "previews" / f"{split}_{i:02d}.png")
        print(f"  [{split} {i}/{count}] {original}: {len(rows)} crater polygons")
    # A split-specific image list avoids accidentally including stale PNGs
    # when preparing fewer images than a previous run.
    (out / f"{split}.txt").write_text(
        "".join(f"./images/{split}/{p.name}\n" for p in used_images),
        encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=20, help="Number of training images (default 20)")
    parser.add_argument("--val", type=int, default=5, help="Number of validation images (default 5)")
    parser.add_argument("--test", type=int, default=0, help="Number of held-out test images (default 0)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--previews", type=int, default=2,
                        help="Save this many overlay previews per split (default 2)")
    parser.add_argument("--offline", action="store_true", help="Use only local COCO/TIFF files")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if min(args.train, args.val, args.test, args.previews) < 0:
        parser.error("Split sizes must be non-negative")
    if not (args.train or args.val or args.test):
        parser.error("Specify at least one image to prepare")

    raw, out = args.raw_dir.resolve(), args.out_dir.resolve()
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {REPO_ID}")
    print(f"Source: {raw}\nYOLO output: {out}")
    print("Notice: source labels are catalog-derived circular footprints, not traced crater rims.\n")
    stats = {}
    for split in SPLITS:
        amount = getattr(args, split)
        if amount:
            print(f"Preparing {amount} {split} images...", flush=True)
            stats[split] = prepare_split(raw, out, split, amount, args.seed, args.offline, args.previews)

    # Absolute path is quoted to support directory names containing spaces on macOS.
    yaml_lines = [f"path: {json.dumps(str(out))}"]
    for split in SPLITS:
        if getattr(args, split):
            yaml_lines.append(f"{split}: {split}.txt")
    yaml_lines.extend(["names:", "  0: crater", ""])
    (out / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")
    (out / "preparation_summary.json").write_text(
        json.dumps({"source": REPO_ID, "seed": args.seed,
                    "split_counts": {s: getattr(args, s) for s in SPLITS},
                    "image_preprocessing": "rasterio band 1; per-image 2nd-98th percentile scaling to uint8",
                    "stats": stats}, indent=2), encoding="utf-8")
    print("\nCompleted. YOLO dataset config:", out / "data.yaml")
    print("Check converted label overlays in:", out / "previews")
    for split, item in stats.items():
        print(f"  {split}: {item['images']} images, {item['craters']} crater instances, "
              f"{item['skipped_annotations']} skipped polygons")
    print("Important: Don't use validation/test images for model training.")
    if not args.train:
        print("This run was for conversion testing only. Add --train N to build a train split.")


if __name__ == "__main__":
    main()
