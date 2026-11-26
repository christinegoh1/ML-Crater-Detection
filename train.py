"""Train a first YOLO11 instance-segmentation baseline on SOMBench WAC craters.

Commands (run from ML-Crater-Detection):
    python train.py --check-only
    python -m pip install ultralytics
    python train.py --epochs 3 --batch 2

After increasing the prepared train/val image counts:
    python train.py --epochs 40 --batch 4 --name baseline_100

All data must have been prepared with prepare_data.py first. The training
annotations are catalog-derived crater footprints, not manually traced rims.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_dataset(data_yaml: Path) -> dict[str, tuple[int, int]]:
    """Check the exact split manifests and YOLO instance-polygons before training."""
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Missing {data_yaml}. First run: python prepare_data.py --train 20 --val 5"
        )
    data_dir = data_yaml.parent
    summary = {}
    images_by_split = {}

    for split in ("train", "val"):
        manifest = data_dir / f"{split}.txt"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Missing {manifest}. Run prepare_data.py with --{split} > 0."
            )

        names = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        if not names:
            raise ValueError(f"No image entries in {manifest}.")
        images_by_split[split] = set()
        n_polygons = 0

        for name in names:
            # prepare_data.py writes entries such as ./images/train/example.png
            name_path = Path(name)
            img_path = name_path if name_path.is_absolute() else data_dir / name_path
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image listed in {manifest}: {img_path}")
            images_by_split[split].add(img_path.resolve())
            label_path = data_dir / "labels" / split / f"{img_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing YOLO label: {label_path}")

            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 7 or len(parts) % 2 != 1 or parts[0] != "0":
                    raise ValueError(f"Bad crater polygon in {label_path}:{line_no}")
                try:
                    coords = [float(x) for x in parts[1:]]
                except ValueError as exc:
                    raise ValueError(f"Non-numeric polygon in {label_path}:{line_no}") from exc
                if not all(math.isfinite(x) and 0 <= x <= 1 for x in coords):
                    raise ValueError(f"Invalid normalized coordinates in {label_path}:{line_no}")
                n_polygons += 1

        summary[split] = (len(names), n_polygons)
        print(f"{split:>5}: {len(names)} images, {n_polygons} polygon labels")

    duplicates = images_by_split["train"] & images_by_split["val"]
    if duplicates:
        raise ValueError(f"Train/val share {len(duplicates)} image file(s); do not train on validation data")
    print("Checks passed: all listed images and individual YOLO polygon labels are present.")
    return summary


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/wac_yolo/data.yaml")
    parser.add_argument("--check-only", action="store_true",
                        help="Check the prepared dataset without importing or training a model")
    parser.add_argument("--model", default="yolo11n-seg.pt",
                        help="Ultralytics instance segmentation checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or 0 (CUDA GPU)")
    parser.add_argument("--workers", type=int, default=0,
                        help="0 is a safe starting point for macOS")
    parser.add_argument("--name", default="baseline_smoke")
    parser.add_argument("--project", type=Path, default=ROOT / "runs/crater")
    args = parser.parse_args()

    data_yaml = args.data.expanduser().resolve()
    summary = check_dataset(data_yaml)
    if args.check_only:
        print("Dataset ready. Next: python -m pip install ultralytics")
        return
    if min(args.epochs, args.batch, args.imgsz) <= 0 or args.workers < 0:
        parser.error("epochs, batch, imgsz must be positive; workers must be nonnegative")

    if summary["train"][0] < 100:
        print("Note: This is a pipeline smoke test on a very small training set.")
        print("Do not report its validation metrics as final model performance.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed for this Python interpreter.\n"
            "Run: python -m pip install ultralytics\n"
            "Then: python train.py --epochs 3 --batch 2"
        ) from exc

    device = select_device(args.device)
    print(f"Training {args.model} on {device} with {args.epochs} epoch(s), "
          f"batch={args.batch}, imgsz={args.imgsz}")
    print("Ultralytics may download pretrained weights on the first run.")

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        seed=42,
        project=str(args.project.expanduser().resolve()),
        name=args.name,
        exist_ok=False,  # don't overwrite earlier experiments
        plots=True,
        save=True,
    )
    trainer = model.trainer
    print("\nTraining complete.")
    print(f"Results folder: {trainer.save_dir}")
    print(f"Best weights: {trainer.best}")
    print("Review results.png, results.csv, and any validation predictions in that folder.")


if __name__ == "__main__":
    main()
