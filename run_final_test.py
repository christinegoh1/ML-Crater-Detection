"""Run a FROZEN 3-method comparison on official SOMBench WAC test tiles.

Prerequisites:
    python prepare_test_data.py
    python run_final_test.py --check-only

Single, untuned final test run:
    python run_final_test.py --weights runs/crater/baseline_smoke-2/weights/best.pt

Requires evaluate.py, evaluate_tiled.py, evaluate_hybrid.py,
compare_crater_methods.py, and prepare_test_data.py in the same folder.

Fixed from validation: full conf=0.10; tiled conf=0.10; hybrid full=0.10,
tile conf=0.35, tile diameter<=24 px. All matched at mask IoU>=0.50.
Never select or retune parameters based on the held-out test results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from prepare_test_data import verify

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "runs" / "crater" / "baseline_smoke-2" / "weights" / "best.pt"
DEFAULT_RAW = ROOT / "data" / "wac_sample"
DEFAULT_YOLO = ROOT / "data" / "wac_yolo"
RUN_DIR = ROOT / "runs" / "crater" / "final_test"
RESULT_DIR = ROOT / "results" / "final_test_comparison"
# FROZEN validation choices: don't tune these on the test split.
CONFIG = {
    "split": "test", "images_expected": 100,
    "full_conf": 0.10, "tiled_conf": 0.10,
    "hybrid_tile_conf": 0.35, "hybrid_tile_max_diameter": 24,
    "tile_size": 256, "tile_overlap": 0.50,
    "tile_global_nms_iou": 0.50,
    "hybrid_merge_mask_iou": 0.50,
    "hybrid_merge_containment": 0.70,
    "match_mask_iou": 0.50, "image_size": 512,
    "max_detections_per_image": 500, "size_cutoffs_px": [16, 48],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_ready(weights: Path, raw: Path, data: Path) -> dict:
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    for file in ("evaluate.py", "evaluate_tiled.py", "evaluate_hybrid.py",
                 "compare_crater_methods.py"):
        if not (ROOT / file).is_file():
            raise FileNotFoundError(f"Missing script: {ROOT / file}")
    result = verify(data, raw)
    return {"checkpoint": str(weights), "checkpoint_sha256": sha256(weights),
            "test_json_sha256": sha256(raw / "test.json"),
            "test_manifest_sha256": sha256(data / "test.txt"),
            "test_dataset_check": result}


def invoke(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_YOLO)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULT_DIR)
    ap.add_argument("--check-only", action="store_true", help="Verify all 100 test images without running inference")
    ap.add_argument("--export-masks", action="store_true",
                    help="Save all instance-mask PNGs; usually unnecessary and uses substantial disk space")
    args = ap.parse_args()
    weights, raw, data = [p.expanduser().resolve() for p in
                          (args.weights, args.raw_dir, args.data_dir)]
    run_dir, results_dir = args.run_dir.resolve(), args.results_dir.resolve()

    checked = check_ready(weights, raw, data)
    print("\nOfficial test dataset and trained checkpoint verified:")
    print(json.dumps(checked, indent=2))
    if args.check_only:
        print("\nReady. No inference has been run; thresholds remain frozen.")
        return
    if run_dir.exists() and any(run_dir.iterdir()):
        ap.error(f"Test output already exists: {run_dir}. Do not silently rerun/tune on test."
                 " To recover a failed run, inspect it or choose a separate --run-dir.")
    if results_dir.exists() and any(results_dir.iterdir()):
        ap.error(f"Results directory already contains files: {results_dir}. Choose a clean --results-dir.")
    run_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "dataset": "nasa-ibm-ai4science/Sombench-WAC-Crater-Detection",
        "evaluation_purpose": "Frozen final test, after validation tuning; no test-set tuning",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": CONFIG,
        "image_preprocessing": "band 1 from TIFF, per-tile 2nd/98th percentile scaling to 8-bit PNG",
        "checkpoint_and_data": checked,
        "script_hashes": {name: sha256(ROOT / name) for name in (
            "evaluate.py", "evaluate_tiled.py", "evaluate_hybrid.py",
            "compare_crater_methods.py", "prepare_data.py", "prepare_test_data.py")},
        "export_masks": args.export_masks,
    }
    (run_dir / "frozen_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    common = ["--weights", str(weights), "--split", "test",
              "--data-dir", str(data), "--coco-file", str(raw / "test.json"),
              "--conf", "0.10", "--match-iou", "0.50", "--imgsz", "512",
              "--max-det", "500", "--previews", "3"]
    if not args.export_masks:
        common.append("--no-export-masks")

    standard = run_dir / "standard"
    tiled = run_dir / "tiled"
    hybrid = run_dir / "hybrid"
    invoke([sys.executable, str(ROOT / "evaluate.py"), *common,
            "--output", str(standard)])
    invoke([sys.executable, str(ROOT / "evaluate_tiled.py"), *common,
            "--output", str(tiled), "--tile-size", "256", "--overlap", "0.5",
            "--nms-iou", "0.5"])
    invoke([sys.executable, str(ROOT / "evaluate_hybrid.py"), *common,
            "--output", str(hybrid), "--tile-conf", "0.35",
            "--tile-max-diameter", "24", "--tile-size", "256",
            "--overlap", "0.5", "--tile-nms-iou", "0.5",
            "--merge-iou", "0.5", "--merge-containment", "0.7"])
    invoke([sys.executable, str(ROOT / "compare_crater_methods.py"),
            "--standard", str(standard), "--tiled", str(tiled),
            "--hybrid", str(hybrid), "--output-dir", str(results_dir)])

    # Archive only small, report-ready files for GitHub; heavy outputs remain in runs/.
    for method, source in (("standard", standard), ("tiled", tiled), ("hybrid", hybrid)):
        dest = results_dir / method
        dest.mkdir(parents=True, exist_ok=True)
        for filename in ("summary.json", "metrics_by_group.csv", "metrics_by_image.csv",
                         "recall_by_size.png", "recall_by_edge.png",
                         "recall_by_catalog_truncation.png", "hybrid_candidates_by_image.csv",
                         "experiment_config.json"):
            path = source / filename
            if path.is_file():
                shutil.copy2(path, dest / filename)
    shutil.copy2(run_dir / "frozen_protocol.json", results_dir / "frozen_protocol.json")
    (results_dir / "README.md").write_text(
        "# Final SOMBench WAC held-out test\n\n"
        "All three methods use the same unchanged 30-epoch checkpoint and all 100 "
        "official test tiles. Configurations were chosen using validation only.\n\n"
        "- Standard: full-image confidence 0.10\n"
        "- Tiled: 256 px crops, 50% overlap, confidence 0.10 + full-image pass\n"
        "- Hybrid: full-image confidence 0.10; tiled confidence 0.35; "
        "max added tile diameter 24 original-image pixels\n"
        "- One-to-one mask matching at IoU >= 0.50; NOT mAP.\n"
        "- Source labels are catalog-derived circular approximations.\n"
        "- See frozen_protocol.json for exact checkpoint/data hashes and settings.\n",
        encoding="utf-8",
    )
    print("\nCompleted. Report-ready files:", results_dir)
    print("Review comparison_summary.csv, comparison_by_group.csv and per-method plots.")
    print("Keep these fixed final test settings; do not select new thresholds from test results.")


if __name__ == "__main__":
    main()
