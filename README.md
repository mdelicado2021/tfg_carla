# Autonomous Lane Perception and Mapping in CARLA

Benchmarking framework focused on autonomous lane perception and mapping in the CARLA Simulator (v0.9.16). The project integrates classical computer vision algorithms and Deep Learning architectures (Custom U-Net, U-Net SMP with ResNet-18, and Ultra-Fast Lane Detection), evaluating both real-time latency (CPU vs. GPU) and multi-scenario segmentation quality under varying maps, camera geometries, and adverse weather conditions.

## Features

* **Multi-Algorithm Pipeline:** Implementation and comparison of classical computer vision filters (Thresholding, Canny, Hough, Sliding Windows) against Deep Learning architectures (Custom U-Net, U-Net SMP ResNet-18, and UFLD v1).
* **Multi-Scenario Dataset & Augmentation:** Parameterized dataset collector generating **755 synchronized RGB + semantic pairs** across multiple maps (`Town04`, `Town01`, `Town02`) and weather presets (`ClearNoon`, `CloudyNoon`, `WetSunset`), coupled with synchronized geometric and photometric data augmentation (flipping, brightness/contrast/gamma jitter, synthetic road glare, and Gaussian blur).
* **Optimized U-Net SMP Pipeline:** Hybrid **BCE + Dice Loss** optimization with a **Region of Interest (ROI) crop** (`y = 240..600`, removing the upper 40% sky/foliage and scaling the road surface to `512×256`), achieving `0.9343` validation IoU and eliminating false positives on wet asphalt.
* **Multi-Scenario Quality Evaluation:** Offline benchmarking module computing pixel-level **IoU, F1-Score (Dice), Precision, and Recall** against CARLA's semantic segmentation ground truth (`RoadLines`), alongside TP/FP/FN visual error overlays.
* **UFLD Fine-Tuning Pipeline:** Automated conversion of CARLA semantic datasets into TuSimple format (`label_data_0313.json` and `seg_label` masks) to recalibrate UFLD row-anchors to the onboard sensor perspective (`800×600`, `FOV 90°`, `pitch -15°`).
* **Low-VRAM Optimization (4 GB):** Memory-safe execution on NVIDIA RTX 3050 Mobile via expandable CUDA segments, CPU-staged checkpoint loading, automatic Docker container cleanup (`--rm`), and Vulkan OffScreen rendering.
* **3D Spatial Projection & ROS 2 Integration:** Conversion of 2D pixel detections into real-world 3D coordinates using CARLA's depth sensors and camera intrinsic matrices, with real-time `PointCloud2` publishing for robotic mapping.
* **Latency Benchmarking:** Strict, isolated measurement of pure algorithmic computational times (CPU and GPU synchronized) across 100 frames per model.

## Prerequisites

* [CARLA Simulator](https://carla.org/) (v0.9.16 via Docker with NVIDIA Container Toolkit)
* [ROS 2](https://docs.ros.org/en/humble/index.html) (Humble recommended, optional for 3D mapping)
* Python 3.12+
* PyTorch (CUDA 12.1+), `segmentation-models-pytorch`, OpenCV, Pygame, NumPy, Matplotlib

## Installation

Clone the main repository and set up the virtual environment:
```bash
git clone https://github.com/your-username/tfg_carla.git
cd tfg_carla
python3 -m venv carla_env
source carla_env/bin/activate
pip install -r requirements.txt
```

## Deploying Third-Party Models

To run UFLD inference and fine-tuning without modifying external source trees (ensuring full reproducibility), clone the required repositories into `src/external/`:

```bash
mkdir -p src/external
cd src/external
git clone https://github.com/jkdxbns/autonomous-driving-carla.git
git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection.git
cd ../..
```

## Project Structure

```Plaintext
├── init_carla.sh                  # Start CARLA 0.9.16 in Vulkan OffScreen Low-VRAM mode (--rm)
├── close_carla.sh                 # Stop and remove containers, clean UE4 processes, and free ports
├── plots/                         # Latency histograms (.pdf), quality metrics (.csv/.pdf), and visual overlays
├── saved_models/                  # Trained neural network weights (.pth, ignored in Git)
├── src/
│   ├── deepL/                     # Deep Learning training, dataset conversion, and inference
│   │   ├── colector_dataset.py    # Parameterized multi-scenario RGB + semantic collector (800x600, pitch -15°)
│   │   ├── dataset_loader.py      # PyTorch dataset loader with photometric & geometric augmentation
│   │   ├── unet_model.py          # Custom U-Net architecture from scratch
│   │   ├── train.py               # Custom U-Net training script
│   │   ├── inference_unet.py      # Custom U-Net real-time inference
│   │   ├── train_unet_smp.py      # U-Net SMP (ResNet-18 + ROI 512x256 + BCE/Dice Loss) training script
│   │   ├── inference_unet_smp.py  # U-Net SMP real-time inference with ROI crop & 3D projection
│   │   ├── prepare_tusimple_dataset.py   # CARLA-to-TuSimple JSON dataset converter
│   │   ├── generate_ufld_seg_labels.py   # Auxiliary seg_label mask generator for UFLD
│   │   ├── train_ufld.py          # UFLD v1 fine-tuning script (reproducible wrapper)
│   │   └── inference_ufld.py      # UFLD v1 fine-tuned real-time inference (800x600 sensor)
│   ├── evaluation/                # Multi-scenario evaluation suite
│   │   ├── capture_eval_dataset.py # Validation dataset recorder (clear highway, wet urban, native FOV)
│   │   ├── metrics.py             # IoU, F1-Score, Precision, and Recall computation
│   │   └── evaluate_models.py     # Offline benchmark generating CSVs, PDFs, and TP/FP/FN mosaics
│   ├── filters/                   # Classical computer vision methods (Thresholding, Canny, Hough, Sliding Windows)
│   ├── external/                  # Third-party repositories (ignored in version control)
│   └── plot_times.py              # Matplotlib script for latency benchmark visualization
├── times/                         # Raw execution time logs (.txt, 100 frames per benchmark)
├── .gitignore
└── README.md
```

## Experimental Quality Benchmarks (150 Frames per Scenario)

Models are evaluated offline against CARLA's semantic `RoadLines` ground truth across contrasting environments using a standardized onboard camera (`800×600`, `FOV 90°`, `z = 1.5 m`, `pitch = -15°`).

### Scenario 1: Clear Highway (`Town04`)

| Model | IoU | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Thresholding (Classical)** | **0.6138** | **0.7451** | **0.9995** | 0.6139 |
| **U-Net SMP (ResNet-18, ROI + BCE/Dice)** | 0.5388 | 0.6914 | 0.7233 | **0.6651** |
| **U-Net (Custom)** | 0.3643 | 0.4993 | 0.8953 | 0.3800 |
| **UFLD (Fine-Tuned)** | 0.0678 | 0.1195 | 0.1376 | 0.1199 |
| **UFLD (Zero-Shot / Base)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Scenario 2: Wet Urban Road with Specular Reflections (`Town05`)

| Model | IoU | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Thresholding (Classical)** | **0.2871** | **0.4353** | 0.2963 | **0.8723** |
| **U-Net SMP (ResNet-18, ROI + BCE/Dice)** | 0.1064 | 0.1402 | **0.9439** | 0.1157 |
| **UFLD (Fine-Tuned)** | 0.0235 | 0.0429 | 0.0864 | 0.0369 |
| **UFLD (Zero-Shot / Base)** | 0.0079 | 0.0156 | 0.0582 | 0.0091 |
| **U-Net (Custom)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Usage

### 1. Multi-Scenario Dataset Collection (CARLA Active)
1. Start the CARLA server:
   ```bash
   ./init_carla.sh
   ```
2. Capture synchronized RGB and semantic masks across different towns and weather conditions:
   ```bash
   python3 src/deepL/colector_dataset.py --map Town01 --weather CloudyNoon --prefix t01_cloudy --count 250
   python3 src/deepL/colector_dataset.py --map Town02 --weather WetSunset --prefix t02_wetsunset --count 250
   ```
3. Stop CARLA and release GPU memory:
   ```bash
   ./close_carla.sh
   ```

### 2. Real-Time Latency Benchmarking (CARLA Active)
1. Start the CARLA server:
   ```bash
   ./init_carla.sh
   ```
2. (Optional) Source the ROS 2 environment if 3D point cloud publishing is required:
   ```bash
   source /opt/ros/humble/setup.bash
   ```
3. Run the desired perception pipeline to collect 100 frames of latency data:
   ```bash
   python3 src/deepL/inference_unet.py
   python3 src/deepL/inference_unet_smp.py
   python3 src/deepL/inference_ufld.py
   ```
4. Generate the comparative latency plots:
   ```bash
   python3 src/plot_times.py
   ```
5. Stop CARLA and release GPU memory before running training or offline evaluation:
   ```bash
   ./close_carla.sh
   ```

### 3. Training & Multi-Scenario Quality Evaluation (CARLA Closed)
1. Train U-Net SMP (ResNet-18 with ROI `512×256`, BCE + Dice Loss, and photometric augmentation):
   ```bash
   python3 src/deepL/train_unet_smp.py
   ```
2. Convert the CARLA dataset to TuSimple format and fine-tune UFLD v1:
   ```bash
   python3 src/deepL/prepare_tusimple_dataset.py
   python3 src/deepL/generate_ufld_seg_labels.py
   python3 src/deepL/train_ufld.py
   ```
3. Run the offline multi-scenario quality evaluation to update CSV tables, PDF charts, and TP/FP/FN visual overlays:
   ```bash
   python3 src/evaluation/evaluate_models.py eval_dataset_town04_clear
   python3 src/evaluation/evaluate_models.py eval_dataset_town05_wet
   ```

## Academic Context
This repository contains the source code for a Bachelor's Thesis in Robotics Software Engineering, developed at Universidad Rey Juan Carlos.