# Automated Rooftop Area and PV Capacity Estimation from Unmanned Aerial Imagery Using Deep-Learning Segmentation

Official reproducible codebase accompanying the MDPI *Algorithms* manuscript:

> **Muhammad Shah Fudhail, Kishore Bingi\*, B Rajanarayan Prusty\*, Rosdiazli Ibrahim, Sugandha Singh, and Muhammad Mudassir Ejaz**, *"Automated Rooftop Area and PV Capacity Estimation from Unmanned Aerial Imagery Using Deep-Learning Segmentation"*, *Algorithms* (MDPI), 2026.

---

## Overview

This repository provides clean, self-contained Python scripts, verified training configurations, and experimental result tables to reproduce every stage of the proposed lightweight, 2D-photogrammetry-free UAV rooftop photovoltaic (PV) assessment pipeline:

1. **Dataset Audit & Leakage-Free Mission-Disjoint Splitting** (`src/audit_and_split.py`): Audits pre-/post-augmentation split counts across 12 UAV flight missions (45–80 m), verifies zero exact-frame overlap, and builds a strictly flight-disjoint split (0% shared videos, holding out unseen 60 m and 80 m flights).
2. **Model Training** (`src/train.py`): Trains `YOLOv8n-seg`, `YOLO11n-seg`, or `YOLO26n-seg` under identical deterministic hyperparameters (`epochs=100`, `imgsz=640`, `batch=16`, `seed=0`, `patience=100`).
3. **Evaluation, Threshold/Resolution Ablation & Qualitative Error Maps** (`src/evaluate.py`): Computes Ultralytics instance-level metrics (Precision, Recall, mAP@50, mAP@50–95, confusion matrix) and per-image pixel-level metrics (mIoU, Dice/F1, Pixel Accuracy, Boundary IoU with dilation ratio 0.02, Absolute & Signed Area Error %), confidence/resolution sensitivity sweeps (`conf ∈ {0.25, 0.42, 0.50, 0.60, 0.704}`, `imgsz ∈ {640, 1280}`), and 300 DPI TP/FP/FN error maps.
4. **Cross-Generation YOLO Architecture Benchmarking** (`src/benchmark_yolo.py`): Reproduces the head-to-head comparison of `YOLOv8n-seg`, `YOLO11n-seg`, and `YOLO26n-seg` (accuracy, boundary sharpness, area error, parameter count, model size, and GPU inference latency).
5. **40 m UAV Video Frame Extraction & OpenCV Stitching** (`src/stitch_40m.py`): Extracts video frames (122 frames at 1920 × 1080), selects 26 evenly spaced overlapping key frames, and builds the panoramic mosaic using OpenCV `Stitcher_SCANS` mode.
6. **Pixel-to-Meter Calibration, Monte Carlo Uncertainty & 2D PV Panel Packing** (`src/calibrate_and_pv.py`): Remaps predicted segmentation masks from `imgsz=640` back to native image resolution (`1811 × 1008` for 40 m; `4000 × 2250` for 45 m), runs deterministic and 10,000-trial Monte Carlo calibration error propagation, computes parametric usability sensitivity (`u ∈ [0.60, 0.85]`), and simulates 2D morphological perimeter setback erosion and discrete rectangular module packing (`1.762 m × 1.134 m`, 485 Wp).

---

## Repository Structure

```text
uav-rooftop-pv-segmentation/
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
│   ├── data.yaml                       # YOLO dataset YAML template
│   └── train_args_verified.yaml        # Exact verified args.yaml from baseline train-4
├── notebooks/
│   └── rooftop_seg_colab.ipynb         # End-to-end Google Colab notebook (T4 GPU)
├── results/                            # Verified CSV outputs reported in the manuscript
│   ├── baseline_test_per_image_metrics.csv
│   ├── exp1_dataset_mission_audit.csv
│   ├── exp1_mission_disjoint_by_mission.csv
│   ├── exp1_split_comparison_summary.csv
│   ├── exp2_yolo_architecture_benchmark.csv
│   ├── exp3_confidence_resolution_sensitivity.csv
│   ├── exp4b_calibration_sensitivity.csv
│   ├── exp4b_monte_carlo_uncertainty.csv
│   ├── exp5a_usability_ratio_sensitivity.csv
│   ├── exp5b_geometric_panel_packing.csv
│   └── table2_verified_hyperparameters.csv
└── src/
    ├── metrics.py                      # Exact pixel-level & Boundary IoU definitions
    ├── audit_and_split.py              # Dataset audit & mission-disjoint split builder
    ├── train.py                        # Training script (YOLOv8n / YOLO11n / YOLO26n)
    ├── evaluate.py                     # Evaluation, threshold sweep & 300 DPI error maps
    ├── benchmark_yolo.py               # Cross-generation YOLO benchmark
    ├── stitch_40m.py                   # 40 m UAV video frame extraction & SCANS stitching
    └── calibrate_and_pv.py             # Calibration, Monte Carlo uncertainty & 2D packing
```

---

## Environment & Software Versions

All experiments were executed on **Google Colab (Nvidia Tesla T4 GPU, 16 GB VRAM)** using Python 3.12 and Ultralytics YOLO:

```bash
git clone https://github.com/mudassirej92/uav-rooftop-pv-segmentation.git
cd uav-rooftop-pv-segmentation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Key verified configuration (`configs/train_args_verified.yaml`):
- **Epochs:** `100` | **Image Size:** `640 × 640` | **Batch Size:** `16` | **Random Seed:** `0` (`deterministic=True`)
- **Optimizer:** `auto` (Ultralytics-selected AdamW, warmup peak `lr0=0.002`, `lrf=0.01`, `weight_decay=0.0005`)
- **LR Scheduler:** Linear decay (`cos_lr=False`), `warmup_epochs=3.0`, `patience=100`, AMP enabled
- **Online Augmentations:** `mosaic=1.0` (`close_mosaic=10`), `fliplr=0.5`, HSV jitter (`0.015/0.7/0.4`), `translate=0.1`, `scale=0.5`, `erasing=0.4`
- **Model Selection Criterion:** Best validation checkpoint (`best.pt`, highest Ultralytics fitness / mask mAP)
- **Standardized Inference:** `conf=0.50`, `imgsz=640`

---

## Dataset Structure

Place the YOLO-formatted V7@UTP rooftop segmentation dataset under `dataset/` (or update `path:` in `configs/data.yaml`):

```text
dataset/
├── data.yaml
├── train/
│   ├── images/   # 457 images (158 unique raw frames with 2x-3x Roboflow augmentation)
│   └── labels/
├── val/
│   ├── images/   # 45 unaugmented images (147 annotated rooftop polygon instances)
│   └── labels/
└── test/
    ├── images/   # 22 unaugmented images (71 annotated rooftop polygon instances)
    └── labels/
```

> **Note on Data Access:** The annotated V7@UTP UAV imagery and trained model weights (`best.pt`) are available from the corresponding authors upon reasonable academic request (due to campus UAV imagery sharing policy); all quantitative per-image and aggregate result tables are included directly in `results/` for full verification.

---

## Reproducing All Manuscript Results

### 1. Dataset Audit & Leakage-Free Mission-Disjoint Split (Table 2 & Table 5)
```bash
python src/audit_and_split.py \
  --dataset-dir ./dataset \
  --out-split-dir ./dataset_mission_split \
  --out-tables-dir ./outputs/tables
```
Then train and evaluate YOLOv8n-seg on the mission-disjoint split (156 train / 39 val / 30 test across unseen 60 m and 80 m flights):
```bash
python src/train.py \
  --model yolov8n-seg.pt \
  --data ./dataset_mission_split/data.yaml \
  --epochs 100 --imgsz 640 --batch 16 --seed 0 \
  --project ./outputs/runs --name exp1_yolov8n_mission_disjoint
```

### 2. Baseline Training & Evaluation (Tables 3–4, Table 7, Figs. 6–7)
```bash
# Train baseline YOLOv8n-seg
python src/train.py \
  --model yolov8n-seg.pt \
  --data ./configs/data.yaml \
  --epochs 100 --imgsz 640 --batch 16 --seed 0 \
  --project ./outputs/runs --name yolov8n_baseline

# Evaluate on val & test splits, run confidence/resolution sweep, and export 300 DPI error maps
python src/evaluate.py \
  --weights ./outputs/runs/yolov8n_baseline/weights/best.pt \
  --data ./configs/data.yaml \
  --dataset-dir ./dataset \
  --conf 0.50 --imgsz 640 \
  --run-sweep --save-error-maps \
  --out-dir ./outputs
```

### 3. Cross-Generation YOLO Benchmark (Table 6 & Fig. 5)
```bash
python src/benchmark_yolo.py \
  --data ./configs/data.yaml \
  --dataset-dir ./dataset \
  --models yolov8n-seg.pt yolo11n-seg.pt yolo26n-seg.pt \
  --epochs 100 --imgsz 640 --batch 16 --conf 0.50 --seed 0 \
  --out-dir ./outputs
```

### 4. 40 m UAV Video Frame Extraction & OpenCV SCANS Stitching (Section 4.2)
```bash
python src/stitch_40m.py \
  --video /path/to/40m_rooftop_flight.mp4 \
  --num-keyframes 26 \
  --out-dir ./outputs/stitch_40m
```

### 5. Calibration, Monte Carlo Uncertainty & 2D PV Panel Packing (Tables 12–14, Figs. 15–17)
Can be run **immediately without a GPU** to reproduce all analytical, Monte Carlo, usability sensitivity, and 2D panel-packing tables & 300 DPI figures (and optionally segment raw 40 m / 45 m images if `--weights` and `--image` are passed):
```bash
python src/calibrate_and_pv.py --out-dir ./outputs
```

---

## Summary of Verified Results

### Leakage-Free Mission-Disjoint Validation (`YOLOv8n-seg`, `τ = 0.50`, `imgsz = 640`)
| Split Protocol | Test Frames | Mean IoU | Mean Dice | Pixel Acc. | Boundary IoU | Mean Area Error (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Frame-Level Split | 22 | 0.9527 | 0.9744 | 0.9784 | 0.8518 | 2.71% |
| Mission-Disjoint (All Unseen Flights) | 30 | **0.9651** | **0.9822** | **0.9906** | **0.9307** | **0.85%** |
| ↳ Unseen 60 m Flight (`60-m-mission-8`) | 15 | 0.9670 ± 0.0040 | 0.9832 ± 0.0021 | 0.9906 | 0.9367 | 0.65 ± 0.44% |
| ↳ Unseen 80 m Altitude (`80m-mission-2`) | 15 | 0.9632 ± 0.0141 | 0.9812 ± 0.0074 | 0.9905 | 0.9246 | 1.04 ± 1.27% |

### Cross-Generation YOLO Benchmark (`epochs=100`, `imgsz=640`, `τ=0.50`, T4 GPU)
| Model | Params (M) | Size (MB) | Latency (ms) | mAP@50 | mAP@50–95 | Mean IoU | Boundary IoU | Mean Area Error (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n-seg | 3.39 | 6.72 | 24.21 | **1.0000** | 0.9788 | 0.9720 | 0.8758 | 0.78% |
| YOLO11n-seg | **2.86** | **5.77** | **20.40** | **1.0000** | **0.9802** | 0.9671 | 0.8759 | 1.43% |
| YOLO26n-seg | 3.08 | 6.31 | 23.59 | 0.9997 | 0.9737 | **0.9744** | **0.8857** | **0.58%** |

### V7@UTP Rooftop Area & Nominal DC PV Capacity (`485 Wp`, `1.762 m × 1.134 m`)
| Method | Native Res. | Pixel Baseline ($W_p$) | Area (m²) | Rel. Dev. vs. Google Maps | 80% Screening (kWp) | 2D Packed (0.5 m setback, 0.30 m gap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Google Maps (Ref.) | — | — | 989.63 | — | 192.06 kWp (396 panels) | 157.14 kWp (324 panels, 65.4% eff.) |
| 40 m (Image Stitching) | 1811 × 1008 | 936 px | 1,037.90 | +4.88% | 201.28 kWp (415 panels) | — |
| 45 m (Single Image) | 4000 × 2250 | 2,996 px | 975.19 | −1.46% | 189.15 kWp (390 panels) | — |

---

## License

Released under the [MIT License](LICENSE).
