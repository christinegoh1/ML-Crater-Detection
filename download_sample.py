"""Download only a handful of real LROC WAC images and COCO crater labels.

Usage: python download_sample.py --samples 5 --split val
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "nasa-ibm-ai4science/Sombench-WAC-Crater-Detection"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "wac_sample"


def polygons(annotation: dict) -> list[list[float]]:
    """Extract nonempty COCO polygon lists (this release provides polygons)."""
    segmentation = annotation.get("segmentation", [])
    if not isinstance(segmentation, list):
        return []
    return [p for p in segmentation if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0]


def download_sample(data_dir: Path, split: str, samples: int, seed: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: https://huggingface.co/datasets/{REPO_ID}")
    print(f"Downloading {split}.json (COCO annotations)...")
    annotation_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=f"{split}.json",
        local_dir=str(data_dir),
    )
    with open(annotation_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    if not images:
        raise RuntimeError(f"No COCO 'images' found in {annotation_path}")

    polygon_counts = Counter(
        ann["image_id"] for ann in anns if polygons(ann) and "image_id" in ann
    )
    candidates = [image for image in images if polygon_counts.get(image.get("id"), 0) > 0]
    if not candidates:
        raise RuntimeError("COCO file contains no images with polygon annotations; check dataset format.")

    rng = random.Random(seed)
    selected = rng.sample(candidates, min(samples, len(candidates)))
    manifest = {
        "source_repo": REPO_ID,
        "split": split,
        "seed": seed,
        "selected_images": selected,
    }
    manifest_path = data_dir / f"selected_{split}.json"

    for index, image in enumerate(selected, 1):
        original_name = image.get("file_name", "")
        if not original_name:
            raise RuntimeError(f"Missing file_name for COCO image {image.get('id')}")
        # The COCO JSON references source .nc files, while the WAC benchmark
        # distributes corresponding images as .tif files in images_tiff/.
        basename = Path(original_name).stem + ".tif"
        remote_path = f"images_tiff/{basename}"
        print(f"[{index}/{len(selected)}] Downloading {remote_path} "
              f"({polygon_counts[image['id']]} crater polygons)")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=remote_path,
            local_dir=str(data_dir),
        )

    # Save selection only after every requested TIFF downloads successfully.
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nDownload complete.")
    print(f"Data directory: {data_dir}")
    print(f"Manifest: {manifest_path}")
    print("Next: python inspect_annotations.py --split " + split)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--samples", type=int, default=5, help="Number of TIFF tiles to download (default 5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    try:
        download_sample(args.data_dir, args.split, args.samples, args.seed)
    except Exception as exc:
        print(f"\nDownload failed: {exc}")
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            print("SSL certificate issue detected. Try:")
            print('  python -m pip install --upgrade certifi')
            print('  export SSL_CERT_FILE="$(python -c \'import certifi; print(certifi.where())\')"')
            print("Then retry, keeping certificate verification enabled.")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
