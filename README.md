# Lunar Crater Detection Using Machine Learning

## Overview

This project uses machine learning to detect and segment craters in lunar surface images. The goal is to improve crater identification for applications such as lunar navigation and landing hazard assessment.

We use the **NASA-IBM SOMBench WAC Crater Detection Dataset** and train a **YOLO11n segmentation model** to identify individual craters. We also explore geometric methods to improve crater center estimation, especially for partially visible craters.

## Project Structure

```text
ML-Crater-Detection/
├── download_sample.py            # Download sample images
├── inspect_annotations.py        # Visualize crater annotations
├── prepare_data.py               # Prepare training/validation data for YOLO
├── train.py                      # Train segmentation model
├── evaluate.py                   # Evaluate standard YOLO predictions
├── evaluate_tiled.py             # Evaluate overlapping tiled inference
├── evaluate_hybrid.py            # Evaluate hybrid inference
├── compare_crater_methods.py     # Compare evaluation results
├── prepare_test_data.py          # Prepare the official test split
├── run_final_test.py             # Run the final three-method comparison
├── geometry/                     # Crater center estimation (see below)
├── run_geometry_experiments.py   # Synthetic-crater experiments
├── evaluate_geometry_real.py     # Center-estimation evaluation on real YOLO masks
├── make_geometry_figures.py      # Figures and summary tables for geometry results
├── requirements.txt              # Dependencies
├── results/                      # Detection results, held-out test summaries, test geometry outputs
├── geometry_results/             # Validation/synthetic geometry outputs, figures and tables
├── data/                         # Downloaded/processed datasets (not committed)
└── runs/                         # Training outputs and model weights (not committed)
```

## Getting Started

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Download and inspect sample images

```bash
python download_sample.py --samples 5
python inspect_annotations.py
```

### 3. Prepare training data

```bash
python prepare_data.py --train 100 --val 20
```

### 4. Train the model

```bash
python train.py --epochs 30 --batch 2
```

### 5. Evaluate on the official test split

```bash
python prepare_test_data.py
python run_final_test.py --weights runs/crater/baseline_smoke-2/weights/best.pt
```

The example weights path matches our local 30-epoch training run; replace it with your own checkpoint path if different. Model weights and downloaded data are not included in the repository.

## Project Goals

- Detect and segment craters in lunar imagery.
- Evaluate performance using precision, recall, and mAP.
- Investigate detection performance for different crater sizes.
- Improve crater center estimation using geometric fitting methods.

## Methods and Results

We compared three ways of using the same trained YOLO11n segmentation model:

- **Standard YOLO:** Run inference on the full image.
- **Tiled YOLO:** Run inference on overlapping image crops to help detect small craters.
- **Hybrid YOLO:** Keep full-image predictions and add selected small-crater predictions from tiled inference.

### Final Test Results

We evaluated the three methods on **100 held-out lunar images** containing **11,381 labeled craters**.

| Metric | Standard | Tiled | Hybrid |
|---|---:|---:|---:|
| Precision | 32.1% | 18.2% | 30.3% |
| Recall | 35.5% | 43.6% | 36.6% |
| F1 score | 33.7% | 25.6% | 33.1% |
| Small-crater recall | 29.2% | 41.3% | 31.2% |

**Key findings:** Tiled inference detected more small craters but produced substantially more false positives. Hybrid inference provided a compromise between recall and precision. Craters cut off by image boundaries remained challenging.

The test metrics use fixed-threshold, one-to-one instance-mask matching at **IoU ≥ 0.50**; they are **not mAP**. The evaluation settings were chosen using validation data and then held fixed for the test split. See `results/final_test_comparison/` and `results/final_test_with_masks/` for saved results and settings.

## Crater Center Estimation

A crater cut off by the image frame has a mask whose centroid is biased toward the visible part, so the center is wrong. The `geometry/` package estimates the center from only the visible rim.

### Method

Existing techniques (least-squares circle fitting, robust losses) are applied to a new problem: centers of frame-clipped craters from predicted masks. The straight-run filter, the acceptance checks and the clip-aware region fit are additions of this project.

1. **Detect clipping:** find which frame sides the mask touches.
2. **Drop artificial edges:** remove points on the frame and, for clipped masks, long axis-aligned straight runs left by cropping the mask to its detection box.
3. **Fit the visible arc:** a geometric circle fit (SciPy `least_squares`, soft-L1 loss) on the remaining rim points. A second estimator fits a frame-clipped anti-aliased disk to the visible mask pixels.
4. **Accept or reject:** a fit is rejected when arc coverage, residual, radius or point count is implausible.

The fitted center may lie outside the image, as the true crater center can. A reliability score (spread of 30 refits on 70% subsamples, divided by radius) is also computed.

| File | Purpose |
|---|---|
| `geometry/centroid_baselines.py` | Box midpoint, mask centroid, all-point circle and ellipse fits |
| `geometry/border_refinement.py` | Border-aware robust circle fit and acceptance checks |
| `geometry/region_refinement.py` | Frame-clipped disk (region) fit |
| `geometry/uncertainty.py` | Refit-spread reliability score and error-versus-retention tools |
| `geometry/synthetic_craters.py` | Synthetic clipped craters with exact ground truth |
| `geometry/geometry_tests.py` | Unit tests |

### Reproduce

```bash
pip install scipy opencv-python pandas pytest
pytest geometry/geometry_tests.py
python run_geometry_experiments.py --n 300 --seed 0
python evaluate_geometry_real.py --run runs/crater/evaluation_val_2
python make_geometry_figures.py
```

Validation and synthetic outputs are written to `geometry_results/`. Held-out test outputs are in `results/geometry_test_standard/` and `results/geometry_test_tiled/`.

### Experiments

- **Synthetic craters:** exact circles and mild ellipses cut to 100, 90, 75, 50 and 25% visible, with and without jagged rims.
- **Perfect-circle control:** each matched crater's catalog circle, cut by its own tile frame, run through the same estimators. This separates fitting error from segmentation error.
- **Real YOLO masks:** predicted masks matched to catalog craters at mask IoU ≥ 0.50; truth is the catalog circle center. Thresholds were chosen on the validation images, and the held-out test split was evaluated afterwards with everything fixed.

### Results

Median center error in pixels, by visible fraction of the crater (synthetic circles, 300 per cell):

| Method | 100% | 90% | 75% | 50% | 25% |
|---|---:|---:|---:|---:|---:|
| Mask centroid | 0.05 | 3.0 | 7.6 | 15.7 | 23.7 |
| Circle fit, all points | 0.05 | 2.8 | 6.5 | 12.8 | 18.4 |
| Ellipse fit, all points | 0.05 | 3.0 | 7.4 | 15.7 | 23.4 |
| Border-aware rim fit | 0.05 | 0.06 | 0.07 | 0.10 | 0.28 |
| Region fit | 0.05 | 0.06 | 0.07 | 0.09 | 0.16 |

- With jagged rims and missing arcs, the 50% cut goes from 15.2 px (centroid) to 1.8 px (border-aware fit).
- With mild ellipses, a circle model leaves an error of about 2 px (15.0 px to 2.2 px at 50%).

### Held-Out Geometry Evaluation

Following the validation experiments, the geometric localization methods were evaluated on predicted segmentation masks generated from the official SOMBench WAC test split of 100 lunar images containing 11,381 labeled craters.

The trained model, detection thresholds, and evaluation parameters remained fixed. Predicted instance masks were exported to evaluate conventional centroid-based methods, circle and ellipse fitting, border-aware robust fitting, and clip-aware region fitting.

Median center error (px) on craters that touch the frame and receive an accepted fit:

| Masks | Matched craters | Touch frame | Accepted fits | Mask centroid | Circle fit | Border-aware fit | Region fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard (full image), YOLO masks | 3,921 | 492 | 218 | 3.7 | 3.8 | 11.9 | 8.1 |
| Standard, perfect-circle control | | | 218 | 1.9 | 1.8 | 0.07 | 0.07 |
| Tiled, YOLO masks | 4,811 | 613 | 344 | 2.8 | 3.1 | 7.7 | 6.3 |
| Tiled, perfect-circle control | | | 344 | 1.3 | 1.2 | 0.08 | 0.08 |

The held-out experiments supported the findings observed during validation (567 matched craters in 20 images; 69 touch the frame, 40 with accepted fits):

- Border-aware geometric fitting achieved subpixel median localization error on ideal circular-mask controls.
- **On real clipped YOLO segmentation masks, conventional mask centroids outperformed the proposed geometric fitting methods.**
- In the failures we inspected, real masks are cropped to the detection box and flatter than the catalog circle, so a short, jagged arc turns small edge errors into large center errors. This is a segmentation-quality problem, not a fitting-code problem.
- Refit spread did not flag bad fits on real masks (rank correlation with error 0.01 on test and −0.02 on validation, versus 0.41 on synthetic craters).
- On unclipped craters (3,429 with standard masks) all methods fall at about 2.3 px, which reflects the approximate catalog labels.

Detailed per-crater localization errors and summary statistics are provided in the `results/` directory.

### Limitations

- The perfect-circle control and the synthetic tests use circles; the circle model leaves a floor of about 2 px on elliptical craters.
- Labels are catalog-derived circles, so the "true" center is itself approximate.
- Accepted fits are a subset of the clipped craters; rejected fits are not scored.

### Future work

- Train and export masks that are not cropped to the detection box, and score center error at the frame.
- Re-detect clipped craters in a shifted window so they appear whole, then compare with the border-aware fit.
- Learn a correction for the residual center offset (needs more clipped craters).
- Fit ellipses and test against traced crater rims instead of catalog circles.

## Dataset

[NASA-IBM SOMBench WAC Crater Detection](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-WAC-Crater-Detection)

The dataset contains real lunar imagery with **catalog-derived approximate crater outlines**, rather than manually traced crater rims.
