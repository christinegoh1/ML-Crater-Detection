"""Prepare SOMBench WAC's official held-out test split WITHOUT modifying data.yaml.

Requires prepare_data.py beside this file. Reuses the SAME rasterio band-1,
per-image 2nd/98th percentile PNG normalization and COCO-to-YOLO polygon
conversion used for train/val; preserves existing train/val manifests.

    python prepare_test_data.py
    python prepare_test_data.py --verify-only

Do not select thresholds or model configurations using these test images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import prepare_data as prep

EXPECTED_TEST_IMAGES = 100


def manifest_stems(data_dir: Path, split: str) -> set[str]:
    manifest = data_dir / f"{split}.txt"
    if not manifest.is_file():
        return set()
    names: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            names.add(Path(line.strip()).stem)
    return names


def verify(data_dir: Path, raw_dir: Path, expected: int = EXPECTED_TEST_IMAGES) -> dict:
    """Check prepared test images, COCO membership, and split disjointness."""
    from PIL import Image

    coco_file = raw_dir / "test.json"
    if not coco_file.is_file():
        raise FileNotFoundError(f"Missing official test annotations: {coco_file}")
    coco = json.loads(coco_file.read_text(encoding="utf-8"))
    official_stems = {Path(im["file_name"]).stem for im in coco["images"]}
    if len(official_stems) != expected:
        raise ValueError(f"Expected {expected} official test tiles, found {len(official_stems)}")

    list_file = data_dir / "test.txt"
    if not list_file.is_file():
        raise FileNotFoundError(f"Missing {list_file}. Run python prepare_test_data.py first.")
    rows = [line.strip() for line in list_file.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    stems = [Path(item).stem for item in rows]
    if len(rows) != expected or len(set(stems)) != expected or set(stems) != official_stems:
        raise ValueError("test.txt must contain all and only the official 100 test tiles, once each")

    for other in ("train", "val"):
        overlap = set(stems) & manifest_stems(data_dir, other)
        if overlap:
            raise ValueError(f"Test data leak into {other} manifest: {sorted(overlap)[:5]}")

    total_labels = 0
    for item in rows:
        path = Path(item)
        path = path if path.is_absolute() else data_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared test image: {path}")
        with Image.open(path) as image:
            if image.size != (512, 512) or image.mode != "L":
                raise ValueError(f"Expected 512x512 grayscale PNG: {path}: {image.size}, {image.mode}")
        label = data_dir / "labels" / "test" / f"{path.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing test polygon label: {label}")
        lines = [l.strip() for l in label.read_text(encoding="utf-8").splitlines() if l.strip()]
        for line in lines:
            parts = line.split()
            if parts[0] != "0" or len(parts) < 7 or len(parts) % 2 != 1:
                raise ValueError(f"Malformed crater polygon label: {label}")
        total_labels += len(lines)

    return {"test_images": len(rows), "test_labels": total_labels,
            "train_images_present": len(manifest_stems(data_dir, "train")),
            "val_images_present": len(manifest_stems(data_dir, "val")),
            "test_vs_train_val_overlap": 0,
            "config_preserved": str(data_dir / "data.yaml")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=prep.DEFAULT_RAW)
    ap.add_argument("--out-dir", type=Path, default=prep.DEFAULT_OUT)
    ap.add_argument("--offline", action="store_true", help="Use locally downloaded test annotations/TIFFs only")
    ap.add_argument("--verify-only", action="store_true", help="Check an already prepared test split; no download")
    ap.add_argument("--previews", type=int, default=2, help="Number of label overlays to save")
    args = ap.parse_args()
    if args.previews < 0:
        ap.error("--previews must be nonnegative")
    raw, out = args.raw_dir.resolve(), args.out_dir.resolve()
    if not args.verify_only:
        print("Preparing ALL 100 official held-out test tiles (no sampling or model tuning).")
        print("Original training/validation sets and data.yaml will not be changed.")
        raw.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        # Calls the exact functions used to convert train/val, including band 1.
        stats = prep.prepare_split(raw, out, "test", EXPECTED_TEST_IMAGES,
                                   seed=42, offline=args.offline,
                                   preview_count=args.previews)
        print("Converted:", stats)
    result = verify(out, raw)
    print("\nTest data verified:")
    print(json.dumps(result, indent=2))
    print("No training/validation files or data.yaml were modified.")


if __name__ == "__main__":
    main()
