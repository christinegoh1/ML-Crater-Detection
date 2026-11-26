"""Visualize individual real lunar crater annotations and export their centers.

Usage: python inspect_annotations.py --split val

This release's annotations are catalog-derived circles; their polygon centroids
are reference-label geometry, NOT verified image-derived crater rim centers.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save PNGs; works without a desktop/notebook
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image, ImageDraw
import rasterio

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data" / "wac_sample"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "wac_sample"


def get_polygons(annotation: dict) -> list[np.ndarray]:
    """Each polygon is a separate (N, 2) array of image pixel coordinates."""
    segments = annotation.get("segmentation", [])
    if not isinstance(segments, list):
        return []  # COCO RLE is intentionally not treated as a polygon
    valid = []
    for flat in segments:
        if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
            continue
        p = np.asarray(flat, dtype=float).reshape(-1, 2)
        if np.isfinite(p).all():
            valid.append(p)
    return valid


def polygon_area_centroid(points: np.ndarray) -> tuple[float, float, float]:
    """Unsigned polygon area and geometry centroid (shoelace formula)."""
    x, y = points[:, 0], points[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x * next_y - next_x * y
    twice_signed_area = float(cross.sum())
    if abs(twice_signed_area) < 1e-8:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(((x + next_x) * cross).sum() / (3 * twice_signed_area))
    cy = float(((y + next_y) * cross).sum() / (3 * twice_signed_area))
    return abs(twice_signed_area) / 2.0, cx, cy


def annotation_centroid(parts: list[np.ndarray]) -> tuple[float, float]:
    items = [polygon_area_centroid(p) for p in parts]
    areas = np.asarray([item[0] for item in items], dtype=float)
    coords = np.asarray([item[1:] for item in items], dtype=float)
    if areas.sum() > 0:
        center = (coords * areas[:, None]).sum(axis=0) / areas.sum()
    else:
        center = coords.mean(axis=0)
    return float(center[0]), float(center[1])


def to_display_grayscale(image: np.ndarray) -> np.ndarray:
    """Robust visualization of scientific imagery, including high-bit-depth TIFF."""
    arr = np.asarray(image).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.float32)
    values = arr[finite]
    low, high = np.percentile(values, [2, 98])
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(arr.shape, dtype=np.float32)
    display = np.clip((np.where(finite, arr, low) - low) / (high - low), 0, 1)
    return display.astype(np.float32)


def touches_edge(parts: list[np.ndarray], bbox: list, width: int, height: int) -> bool:
    if len(bbox) == 4:
        x, y, w, h = [float(value) for value in bbox]
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            return True
    return any(((p[:, 0] <= 1) | (p[:, 1] <= 1) |
                (p[:, 0] >= width - 1) | (p[:, 1] >= height - 1)).any() for p in parts)


def inspect(data_dir: Path, output_dir: Path, split: str, max_images: int | None) -> None:
    metadata = json.loads((data_dir / f"{split}.json").read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / f"selected_{split}.json").read_text(encoding="utf-8"))
    selected_images = manifest["selected_images"]
    if max_images:
        selected_images = selected_images[:max_images]

    by_image = defaultdict(list)
    for ann in metadata.get("annotations", []):
        by_image[ann.get("image_id")].append(ann)

    output_dir.mkdir(parents=True, exist_ok=True)
    centers = []
    total_polygons, total_edges = 0, 0
    for idx, record in enumerate(selected_images, start=1):
        # Annotation metadata refers to .nc; downloaded image is the matching .tif.
        name = Path(record["file_name"]).stem + ".tif"
        image_path = data_dir / "images_tiff" / name
        # Rasterio (GDAL) supports scientific TIFFs that Pillow cannot decode,
        # including 64-bit floating-point images.
        try:
            with rasterio.open(image_path) as src:
                image_data = src.read(1, masked=True).filled(np.nan)
                print(f"  Reading {name}: {src.width}x{src.height}, "
                      f"{src.count} band(s), dtype={src.dtypes[0]}")
        except rasterio.errors.RasterioIOError as exc:
            raise RuntimeError(
                f"Could not read TIFF: {image_path}\n"
                "Check the downloaded file with: file <path-to-tif>. "
                "If it is incomplete, re-download that image."
            ) from exc
        gray = to_display_grayscale(image_data)
        height, width = gray.shape
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Original LROC WAC image")
        axes[1].imshow(gray, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Catalog crater outlines + centroids")
        n_craters, n_edge = 0, 0
        for ann in by_image.get(record["id"], []):
            parts = get_polygons(ann)
            if not parts:
                continue
            n_craters += 1
            x, y = annotation_centroid(parts)
            near_edge = touches_edge(parts, ann.get("bbox", []), width, height)
            n_edge += int(near_edge)
            for part in parts:
                axes[1].add_patch(Polygon(part, fill=False, edgecolor="cyan", linewidth=0.8))
                draw.polygon([tuple(map(float, point)) for point in part], fill=255)
            axes[1].plot(x, y, ".", color="yellow", markersize=2.5)
            bbox = ann.get("bbox", [None, None, None, None])
            centers.append({
                "image": name,
                "image_id": record["id"],
                "annotation_id": ann.get("id"),
                "center_x_px": round(x, 3),
                "center_y_px": round(y, 3),
                "bbox_x": bbox[0], "bbox_y": bbox[1],
                "bbox_w": bbox[2], "bbox_h": bbox[3],
                "near_image_edge": near_edge,
                "polygon_parts": len(parts),
            })

        axes[2].imshow(np.asarray(mask), cmap="gray", vmin=0, vmax=255)
        axes[2].set_title("Combined binary footprint mask\n(individual objects remain in COCO)")
        for ax in axes:
            ax.set_xlim(0, width)
            ax.set_ylim(height, 0)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{name} | {n_craters} labeled craters | {n_edge} near tile edges")
        fig.tight_layout()
        out_file = output_dir / f"preview_{idx:02d}.png"
        fig.savefig(out_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
        total_polygons += n_craters
        total_edges += n_edge
        print(f"[{idx}/{len(selected_images)}] {name}: "
              f"{n_craters} crater instances, {n_edge} near edges -> {out_file}")

    if centers:
        csv_path = output_dir / "crater_centers.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(centers[0]))
            writer.writeheader()
            writer.writerows(centers)
        print(f"\nSaved {len(centers)} crater center records: {csv_path}")
    else:
        print("\nWARNING: No polygon annotations found in the downloaded images.")
    print(f"Total crater instances: {total_polygons}; near-image-edge candidates: {total_edges}")
    print("Important: centroids come from approximate catalog polygons, not visually traced rims.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--max-images", type=int, default=None)
    args = p.parse_args()
    if args.max_images is not None and args.max_images < 1:
        p.error("--max-images must be >= 1")
    try:
        inspect(args.data_dir, args.output_dir, args.split, args.max_images)
    except FileNotFoundError as exc:
        p.exit(2, f"Missing data file: {exc}\nFirst run: python download_sample.py --samples 5\n")


if __name__ == "__main__":
    main()
