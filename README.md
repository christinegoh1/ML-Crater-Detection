# Lunar Crater Detection Using Machine Learning

## Overview

This project uses machine learning to detect and segment craters in lunar surface images. The goal is to improve crater identification for applications such as lunar navigation and landing hazard assessment.

We use the **NASA-IBM SOMBench WAC Crater Detection Dataset** and train a **YOLO11n segmentation model** to identify individual craters. We also explore geometric methods to improve crater center estimation, especially for partially visible craters.

## Project Structure

```text
ML-Crater-Detection/
├── download_sample.py       # Download sample images
├── inspect_annotations.py   # Visualize crater annotations
├── prepare_data.py          # Prepare data for YOLO
├── train.py                 # Train segmentation model
├── requirements.txt         # Dependencies
├── data/                    # Datasets
└── runs/                    # Training results
```

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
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

## Project Goals

- Detect and segment craters in lunar imagery.
- Evaluate performance using precision, recall, and mAP.
- Investigate detection performance for different crater sizes.
- Improve crater center estimation using geometric fitting methods.

## Dataset

[NASA-IBM SOMBench WAC Crater Detection](https://huggingface.co/datasets/nasa-ibm-ai4science/Sombench-WAC-Crater-Detection)

The dataset contains real lunar imagery with catalog-derived crater annotations.