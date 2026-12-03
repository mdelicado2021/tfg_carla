# Autonomous Lane Perception and Mapping in CARLA

Benchmarking framework focused on autonomous lane perception and mapping in the CARLA Simulator (v0.9.16). The project integrates classical computer vision algorithms and Deep Learning architectures (Custom U-Net, U-Net SMP with ResNet-18, Ultra-Fast Lane Detection v1, and Ultra-Fast Lane Detection v2), evaluating both real-time latency (CPU vs. GPU) and multi-scenario segmentation quality under varying maps, camera geometries, and adverse weather conditions.

## Features

* **Multi-Algorithm Pipeline:** Implementation and comparison of classical computer vision filters (Thresholding, Canny, Hough, Sliding Windows) against Deep Learning architectures (Custom U-Net, U-Net SMP ResNet-18, UFLD v1, and UFLD v2).
* **Multi-Scenario & Multi-Weather Dataset (2,500 Samples):** Parameterized dataset collector (`capture_multiclima.py`) generating **2,500 synchronized RGB + semantic pairs** (`800×600`, `FOV 90°`, `z = 1.5 m`, `pitch = -15°`) across 5 contrasting map/weather blocks (500 frames each): `Town04` (`ClearNoon`), `Town04` (`WetNoon`), `Town05` (`HardRainNoon`), `Town03_Opt` (`ClearSunset`), and `Town10HD_Opt` (`WetSunset`), coupled with synchronized geometric and photometric data augmentation.
* **Optimized U-Net SMP Pipeline:** ResNet-18 encoder with hybrid **BCE + Dice Loss** and a **Region of Interest (ROI) crop** (`y = 240..600`, removing the upper 40% sky/foliage and scaling the road surface to `512×256`), achieving `0.8959` validation IoU and `0.8210` test IoU under heavy rain (`Town05`) at `90.1 FPS`.
* **UFLD v1 & UFLD v2 Anchor Pipelines:** Automated conversion of CARLA semantic datasets into TuSimple format (`train_gt.txt`, `seg_label` masks, and `tusimple_anno_cache.json`) to benchmark both zero-shot TuSimple checkpoints and fine-tuned models for row-anchor (UFLD v1) and hybrid row+column anchor (UFLD v2) architectures.
* **Multi-Scenario Quality & Latency Evaluation:** Offline benchmarking module computing pixel-level **IoU, F1-Score (Dice), Precision, and Recall** against CARLA's semantic `RoadLines` ground truth (with 4 px polyline rasterization calibrated to CARLA lane widths), alongside TP/FP/FN visual error overlays and synchronized CPU/GPU latency logs over 100 frames.
* **Low-VRAM Optimization (4 GB):** Memory-safe training and inference on NVIDIA RTX 3050 Mobile via `FP16` mixed precision (`torch.amp.autocast`), gradient accumulation, expandable CUDA segments, CPU-staged checkpoint conversion, automatic Docker container cleanup (`--rm`), and Vulkan OffScreen rendering.
* **3D Spatial Projection & ROS 2 Integration:** Conversion of 2D pixel detections into real-world 3D coordinates using CARLA's depth sensors and camera intrinsic matrices, with real-time `PointCloud2` publishing for robotic mapping.

## Prerequisites

* [CARLA Simulator](https://carla.org/) (v0.9.16 via Docker with NVIDIA Container Toolkit)
* [ROS 2](https://docs.ros.org/en/humble/index.html) (Humble/Rolling, optional for 3D point cloud publishing)
* Python 3.12+
* PyTorch (CUDA 12.1+), `segmentation-models-pytorch`, OpenCV, Pygame, NumPy, Matplotlib

## Installation

Clone the main repository and set up the virtual environment:
```bash
git clone [https://github.com/your-username/tfg_carla.git](https://github.com/your-username/tfg_carla.git)
cd tfg_carla
python3 -m venv carla_env
source carla_env/bin/activate
pip install -r requirements.txt
```

## Deploying Third-Party Models

To run UFLD v1 and UFLD v2 inference and fine-tuning without modifying external source trees (ensuring full reproducibility), clone the required repositories into `src/external/`:

```bash
mkdir -p src/external
cd src/external
git clone [https://github.com/jkdxbns/autonomous-driving-carla.git](https://github.com/jkdxbns/autonomous-driving-carla.git)
git clone [https://github.com/cfzd/Ultra-Fast-Lane-Detection.git](https://github.com/cfzd/Ultra-Fast-Lane-Detection.git)
git clone [https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git)
cd ../..
```

## Project Structure

```Plaintext
├── init_carla.sh                  # Start CARLA 0.9.16 in Vulkan OffScreen Low-VRAM mode (--rm)
├── close_carla.sh                 # Stop and remove containers, clean UE4 processes, and free ports
├── plots/                         # Latency histograms (.pdf), quality metrics (.csv/.pdf), and visual overlays
├── saved_models/                  # Trained neural network weights (.pth, ignored in Git)
├── src/
│   ├── capture_multiclima.py      # Resumable 2,500-frame multi-town & multi-weather collector
│   ├── deepL/                     # Deep Learning training, dataset conversion, and inference
│   │   ├── colector_dataset.py    # Single-scenario RGB + semantic collector (800x600, pitch -15°)
│   │   ├── dataset_loader.py      # PyTorch dataset loader with photometric & geometric augmentation
│   │   ├── unet_model.py          # Custom U-Net architecture from scratch
│   │   ├── train_unet.py          # Custom U-Net FP16 training script (gradient accumulation)
│   │   ├── inference_unet.py      # Custom U-Net real-time inference
│   │   ├── train_unet_smp.py      # U-Net SMP (ResNet-18 + ROI 512x256 + BCE/Dice Loss) FP16 training
│   │   ├── inference_unet_smp.py  # U-Net SMP real-time inference with ROI crop & 3D projection
│   │   ├── prepare_tusimple_dataset.py   # CARLA-to-TuSimple dataset converter (UFLD v1)
│   │   ├── generate_ufld_seg_labels.py   # Auxiliary seg_label mask generator for UFLD v1
│   │   ├── train_ufld.py          # UFLD v1 fine-tuning script
│   │   ├── inference_ufld.py      # UFLD v1 real-time inference
│   │   ├── prepare_tusimple_v2.py # Hybrid row/column anchor cache generator (UFLD v2)
│   │   ├── train_ufld_v2.py       # UFLD v2 fine-tuning script (frozen ResNet-18 backbone)
│   │   └── inference_ufld_v2.py   # UFLD v2 FP16 real-time inference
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

## Experimental Latency Benchmarks (100 Frames per Model)

Pure algorithmic execution times measured on an AMD Ryzen 7 7435HS (CPU) and NVIDIA GeForce RTX 3050 Mobile 4 GB (GPU):

| Algorithm / Model | Device | Mean Latency (ms) | Std. Dev. (ms) | Throughput (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| **Thresholding (Classical)** | CPU | **4.13** | 0.59 | **242.3** |
| **Canny Edge Detection** | CPU | 8.69 | 1.25 | 115.0 |
| **U-Net SMP (ResNet-18, ROI 512×256)** | **GPU** | **11.10** | 1.60 | **90.1** |
| **Hough Transform** | CPU | 12.83 | 1.89 | 77.9 |
| **UFLD v2 (ResNet-18 Hybrid Anchors)** | **GPU** | **14.94** | 1.35 | **66.9** |
| **Sliding Windows** | CPU | 15.10 | 2.00 | 66.2 |
| **UFLD v1 (ResNet-18 Row Anchors)** | **GPU** | 21.01 | 2.21 | 47.6 |
| **U-Net (Custom, 800×600)** | **GPU** | 33.71 | 1.30 | 29.7 |
| **U-Net SMP (ResNet-18, ROI 512×256)** | CPU | 60.97 | 4.43 | 16.4 |
| **UFLD v2 (ResNet-18 Hybrid Anchors)** | CPU | 75.92 | 2.79 | 13.2 |
| **UFLD v1 (ResNet-18 Row Anchors)** | CPU | 78.96 | 6.37 | 12.7 |
| **U-Net (Custom, 800×600)** | CPU | 491.14 | 19.10 | 2.0 |

## Experimental Quality Benchmarks (150 Frames per Scenario)

Models trained on the **2,500-frame multi-weather dataset** are evaluated offline against CARLA's semantic `RoadLines` ground truth across contrasting environments using a standardized onboard camera (`800×600`, `FOV 90°`, `z = 1.5 m`, `pitch = -15°`).

### Scenario 1: Clear Highway (`Town04`)

| Model | IoU | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **U-Net (Custom, 800×600)** | **0.7209** | **0.8349** | 0.8799 | **0.7949** |
| **Thresholding (Classical)** | 0.6138 | 0.7451 | **0.9995** | 0.6139 |
| **U-Net SMP (ResNet-18, ROI + BCE/Dice)** | 0.5491 | 0.7006 | 0.7075 | 0.6941 |
| **UFLD v2 (Zero-Shot / TuSimple Base)** | 0.1632 | 0.2795 | 0.2098 | 0.4776 |
| **UFLD v2 (Fine-Tuned)** | 0.1341 | 0.2302 | 0.3260 | 0.1852 |
| **UFLD v1 (Fine-Tuned)** | 0.1081 | 0.1900 | 0.3289 | 0.1438 |
| **UFLD v1 (Zero-Shot / Base)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Scenario 2: Wet Urban Road with Specular Reflections (`Town05`)

| Model | IoU | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **U-Net SMP (ResNet-18, ROI + BCE/Dice)** | **0.8210** | **0.8990** | 0.9273 | **0.8732** |
| **Thresholding (Classical)** | 0.2871 | 0.4353 | 0.2963 | 0.8723 |
| **UFLD v2 (Zero-Shot / TuSimple Base)** | 0.0620 | 0.1078 | 0.1406 | 0.0959 |
| **U-Net (Custom, 800×600)** | 0.0576 | 0.1049 | **0.9701** | 0.0579 |
| **UFLD v2 (Fine-Tuned)** | 0.0444 | 0.0763 | 0.2525 | 0.0487 |
| **UFLD v1 (Fine-Tuned)** | 0.0215 | 0.0380 | 0.1118 | 0.0250 |
| **UFLD v1 (Zero-Shot / Base)** | 0.0037 | 0.0073 | 0.0548 | 0.0040 |

### Key Experimental Takeaways
* **Best Overall Trade-off (`U-Net SMP`):** Combines real-time GPU execution (`11.10 ms`, `90.1 FPS`) with high generalization across adverse weather (`0.8210 IoU` and `0.8990 F1-Score` under heavy rain in `Town05`), completely suppressing wet-asphalt glare false positives that degrade classical thresholding (`0.2871 IoU`).
* **Highest Clear-Weather Precision (`U-Net Custom`):** Operating at native `800×600` resolution achieves the top accuracy on clear highways (`0.7209 IoU`, `0.8349 F1-Score`), at the cost of higher GPU latency (`33.71 ms`) and sensitivity to domain shifts under heavy rain (`0.0576 IoU`).
* **Anchor-Based Detectors (`UFLD v1 & v2`):** Offer fast GPU inference (`14.94 ms` for UFLD v2) and improved precision after fine-tuning (`0.3260` in clear highway, `0.2525` in rain), but underperform dense segmentation models in strict pixel-level metrics due to the steep camera pitch (`-15°`) and sharp urban turns.

## Usage

### 1. Multi-Scenario & Multi-Weather Dataset Collection (CARLA Active)
1. Start the CARLA server:
   ```bash
   ./init_carla.sh
   ```
2. Run the resumable 2,500-frame multi-weather collector (500 frames per town/weather block):
   ```bash
   python3 src/capture_multiclima.py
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
   python3 src/deepL/inference_ufld_v2.py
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
1. Train Custom U-Net (`FP16`) and U-Net SMP (`ResNet-18` with ROI `512×256`, `BCE + Dice Loss`, and photometric augmentation):
   ```bash
   python3 src/deepL/train_unet.py
   python3 src/deepL/train_unet_smp.py
   ```
2. Convert the CARLA dataset to TuSimple format and fine-tune UFLD v1 and UFLD v2:
   ```bash
   python3 src/deepL/prepare_tusimple_dataset.py
   python3 src/deepL/generate_ufld_seg_labels.py
   python3 src/deepL/prepare_tusimple_v2.py
   python3 src/deepL/train_ufld.py
   python3 src/deepL/train_ufld_v2.py
   ```
3. Run the offline multi-scenario quality evaluation to update CSV tables, PDF charts, and TP/FP/FN visual overlays:
   ```bash
   python3 src/evaluation/evaluate_models.py eval_dataset_town04_clear
   python3 src/evaluation/evaluate_models.py eval_dataset_town05_wet
   ```

## Academic Context
This repository contains the source code for a Bachelor's Thesis in Robotics Software Engineering, developed at Universidad Rey Juan Carlos.