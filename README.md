# Lunar Crater Detection Using Machine Learning

## Overview

This project uses machine learning to detect and segment craters in lunar surface images. The goal is to improve crater identification for applications such as lunar navigation and landing hazard assessment.

We use the **NASA-IBM SOMBench WAC Crater Detection Dataset** and train a **YOLO11n segmentation model** to identify individual craters. We also explore geometric methods to improve crater center estimation, especially for partially visible craters.

## Project Structure

```text
ML-Crater-Detection/
├── download_sample.py       # Download sample images
├── inspect_annotations.py   # Visualize crater annotations
├── prepare_data.py          # Prepare training/validation data for YOLO
├── train.py                 # Train segmentation model
├── evaluate.py              # Evaluate standard YOLO predictions
├── evaluate_tiled.py        # Evaluate overlapping tiled inference
├── evaluate_hybrid.py       # Evaluate hybrid inference
├── compare_crater_methods.py # Compare evaluation results
├── prepare_test_data.py     # Prepare the official test split
├── run_final_test.py        # Run the final three-method comparison
├── requirements.txt         # Dependencies
├── results/                 # Saved experiment summaries and plots
├── data/                    # Downloaded/processed datasets (not committed)
└── runs/                    # Training outputs and model weights (not committed)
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

The test metrics use fixed-threshold, one-to-one instance-mask matching at **IoU ≥ 0.50**; they are **not mAP**. The evaluation settings were chosen using validation data and then held fixed for the test split. See `results/final_test_comparison/` for saved results and settings.

## Dataset

[NASA-IBM SOMBench WAC Crater Detection](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-WAC-Crater-Detection)

The dataset contains real lunar imagery with **catalog-derived approximate crater outlines**, rather than manually traced crater rims.