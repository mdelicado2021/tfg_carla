# Autonomous Lane Perception and Mapping in CARLA

Benchmarking framework focused on autonomous lane perception and mapping in the CARLA Simulator (v0.9.16). The project evaluates and compares three Deep Learning lane detection architectures under a unified preprocessing pipeline (**Custom U-Net**, **U-Net SMP with ResNet-18**, and **Ultra-Fast Lane Detection v2**), measuring both real-time latency (Forward vs. End-to-End on CPU and GPU) and multi-scenario segmentation quality across clear highways and wet urban roads.

## Features

* **Unified 30% ROI Preprocessing Pipeline:** All three evaluated Deep Learning models receive the exact same effective camera field of view (`y = 180..600` on `800×600` frames, removing the upper 30% sky/foliage), disabling UFLD v2's secondary internal crop (`CROP_RATIO = 1.0`) and aligning its vertical anchors (`y = 20..680`) to ensure a strictly fair comparison.

* **Multi-Scenario & Multi-Weather Dataset (2,500 Samples):** Parameterized dataset collector (`capture_multiclima.py`) generating **2,500 synchronized RGB + semantic pairs** (`800×600`, `FOV 90°`, `z = 1.5 m`, `pitch = -15°`) across 5 contrasting map/weather blocks (500 frames each): `Town04` (`ClearNoon`), `Town04` (`WetNoon`), `Town05` (`HardRainNoon`), `Town03_Opt` (`ClearSunset`), and `Town10HD_Opt` (`WetSunset`), coupled with synchronized geometric and photometric data augmentation.

* **Dense Segmentation vs. Hybrid Anchor Architectures:**

  * **Custom U-Net:** Trained from scratch with `FP16` mixed precision on the 30% ROI scaled to `512×256`, achieving `0.7935` validation IoU and `0.8037` test IoU under heavy rain (`Town05`).

  * **U-Net SMP (ResNet-18):** Encoder-decoder architecture trained with hybrid **BCE + Dice Loss** on the 30% ROI (`512×256`), reaching `0.8562` validation IoU, `0.8254` test IoU in heavy rain, and `134.9 FPS` end-to-end on GPU.

  * **UFLD v2 (ResNet-18 Hybrid Row/Column Anchors):** Automated conversion of CARLA semantic masks into TuSimple format (`prepare_tusimple_dataset.py` and `prepare_tusimple_v2.py`), filtering horizontal stop-line components (`height >= 0.35 * width`) and aligning 56 row anchors and 41 column anchors across the 30% ROI. Trained for **100 epochs** from an **ImageNet-pretrained ResNet-18 backbone + random head** (100% unfrozen, differential `AdamW` learning rate `1e-5` / `1e-4`, 250-iteration linear warmup, cosine decay, and contiguous block-based 80/20 `train/val` split).

* **Strict & Geometric Quality Evaluation + E2E Latency Suite:** Offline evaluation (`evaluate_models.py`) computing pixel-level **IoU, F1-Score (Dice), Precision, Recall**, and spatial-tolerance **Geometric F1-Score (**$\pm 6\text{ px}$**)** alongside 4-panel TP/FP/FN visual overlays, paired with `benchmark_latency.py` to measure both pure network forward time and full end-to-end pipeline latency on GPU and CPU.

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
git clone https://github.com/your-username/tfg_carla.git
cd tfg_carla
python3 -m venv carla_env
source carla_env/bin/activate
pip install -r requirements.txt
```

## Deploying Third-Party Models

To run UFLD v2 inference and training without modifying external source trees (ensuring full reproducibility), clone the required repository into `src/external/`:

```bash
mkdir -p src/external
cd src/external
git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git
cd ../..
```

## Project Structure

```plaintext
├── init_carla.sh                  # Start CARLA 0.9.16 in Vulkan OffScreen Low-VRAM mode (--rm)
├── close_carla.sh                 # Stop and remove containers, clean UE4 processes, and free ports
├── plots/                         # Latency charts (.pdf/.csv), quality metrics (.csv/.pdf), loss curves, and visual overlays
├── saved_models/                  # Trained neural network weights (*_roi30*.pth, ignored in Git)
├── src/
│   ├── capture_multiclima.py      # Resumable 2,500-frame multi-town & multi-weather collector
│   ├── deepL/                     # Deep Learning training, dataset conversion, and inference
│   │   ├── colector_dataset.py    # Single-scenario RGB + semantic collector (800x600, pitch -15°)
│   │   ├── dataset_loader.py      # PyTorch dataset loader with photometric & geometric augmentation
│   │   ├── unet_model.py          # Custom U-Net architecture from scratch
│   │   ├── train_unet.py          # Custom U-Net FP16 training script (30% ROI, 512x256)
│   │   ├── inference_unet.py      # Custom U-Net real-time inference
│   │   ├── train_unet_smp.py      # U-Net SMP (ResNet-18 + 30% ROI 512x256 + BCE/Dice Loss) training
│   │   ├── inference_unet_smp.py  # U-Net SMP real-time inference with ROI crop & 3D projection
│   │   ├── prepare_tusimple_dataset.py # CARLA-to-TuSimple converter (30% ROI + stop-line filtering)
│   │   ├── prepare_tusimple_v2.py # Hybrid row/column anchor cache generator (UFLD v2)
│   │   ├── train_ufld_v2.py       # UFLD v2 training (ImageNet backbone, 100ep, diff. LR, block val split)
│   │   └── inference_ufld_v2.py   # UFLD v2 FP16 real-time inference
│   ├── evaluation/                # Multi-scenario quality and latency evaluation suite
│   │   ├── capture_eval_dataset.py # Validation dataset recorder (clear highway & wet urban)
│   │   ├── metrics.py             # Pixel-level IoU, F1-Score, Precision, and Recall computation
│   │   ├── evaluate_models.py     # Offline benchmark generating CSVs, PDFs, and 4-panel TP/FP/FN mosaics
│   │   ├── compare_ufld_v2.py     # Side-by-side comparison of TuSimple FT vs. ImageNet 100ep UFLD v2
│   │   └── benchmark_latency.py   # Synchronized GPU & CPU Forward + End-to-End latency benchmark
│   ├── filters/                   # Classical computer vision baselines (Thresholding, Canny, Hough, Sliding Windows)
│   ├── external/                  # Third-party repositories (ignored in version control)
│   └── plot_times.py              # Matplotlib script for live inference time visualization
├── times/                         # Raw execution time logs (.txt)
├── .gitignore
└── README.md
```

## Experimental Latency Benchmarks (Unified 30% ROI)

Execution times measured on an **AMD Ryzen 7 7435HS (CPU)** and **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)** across 150 GPU iterations (30 warmup) and 40 CPU iterations (10 warmup). Both pure network **Forward** latency and full **End-to-End (E2E)** pipeline latency (30% ROI crop, resizing, host-to-device transfer, network inference, and full-frame mask reconstruction) are reported:

### GPU Latency (`NVIDIA GeForce RTX 3050 Laptop GPU`)

| Model | Forward (ms) | Pipeline E2E (ms) | E2E Throughput (FPS) |
| :--- | :---: | :---: | :---: |
| **U-Net SMP (ResNet-18, 512×256)** | 5.92 | **7.41 ± 0.63** | **134.9** |
| **UFLD v2 (ResNet-18, 800×320)** | **4.71** | 16.36 ± 0.99 | 61.1 |
| **U-Net (Custom, 512×256)** | 26.21 | 28.76 ± 1.16 | 34.8 |

### CPU Latency (`AMD Ryzen 7 7435HS`)

| Model | Forward (ms) | Pipeline E2E (ms) | E2E Throughput (FPS) |
| :--- | :---: | :---: | :---: |
| **U-Net SMP (ResNet-18, 512×256)** | 46.21 | **47.59 ± 0.61** | **21.0** |
| **UFLD v2 (ResNet-18, 800×320)** | **44.93** | 52.92 ± 2.68 | 18.9 |
| **U-Net (Custom, 512×256)** | 390.79 | 391.99 ± 9.12 | 2.6 |

## Experimental Quality Benchmarks (150 Frames per Scenario)

All three models are trained on the **2,500-frame multi-weather dataset** with the unified **30% ROI (`800×420`)** and evaluated offline against CARLA's semantic `RoadLines` ground truth (`800×600`, `FOV 90°`, `z = 1.5 m`, `pitch = -15°`). In addition to strict pixel-level metrics, **Geometric F1 (`±6 px`)** evaluates trajectory alignment within a 6-pixel spatial tolerance radius so continuous polylines predicted over dashed markings are not overly penalized.

### Scenario 1: Clear Highway (`Town04`)

| Model | IoU | F1-Score | Geometric F1 (`±6 px`) | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net SMP (ResNet-18)** | **0.5205** | **0.6756** | 0.9822 | 0.6634 | **0.6885** |
| **U-Net (Custom)** | 0.5176 | 0.6725 | **0.9878** | **0.6774** | 0.6678 |
| **UFLD v2 (ImageNet, 100 ep.)** | 0.2119 | 0.3344 | 0.4995 | 0.5109 | 0.2734 |

### Scenario 2: Wet Urban Road with Specular Reflections (`Town05`)

| Model | IoU | F1-Score | Geometric F1 (`±6 px`) | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net SMP (ResNet-18)** | **0.8254** | **0.9012** | **0.9804** | **0.9225** | 0.8814 |
| **U-Net (Custom)** | 0.8037 | 0.8879 | 0.9742 | 0.8934 | **0.8829** |
| **UFLD v2 (ImageNet, 100 ep.)** | 0.1387 | 0.2341 | 0.3673 | 0.3833 | 0.1816 |

### UFLD v2 Ablation: Partial TuSimple FT vs. Full ImageNet Training (100 Epochs)

Unfreezing the entire ResNet-18 backbone (`conv1`–`layer4`) and training from ImageNet weights with a random head (`lr_backbone = 1e-5`, `lr_head = 1e-4`, 250-step linear warmup, best `val_loss = 3.5731` at epoch 92) more than doubled UFLD v2's wet-urban accuracy:

| Scenario | Training Setup | IoU | F1-Score | Geometric F1 (`±6 px`) | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Town04_clear` | TuSimple FT (early layers frozen) | 0.2049 | 0.3283 | 0.4907 | 0.4162 | **0.2948** |
| `Town04_clear` | **ImageNet 100 ep. (100% unfrozen)** | **0.2119** | **0.3344** | **0.4995** | **0.5109** | 0.2734 |
| `Town05_wet` | TuSimple FT (early layers frozen) | 0.0597 | 0.0952 | 0.1666 | 0.1634 | 0.0702 |
| `Town05_wet` | **ImageNet 100 ep. (100% unfrozen)** | **0.1387** | **0.2341** | **0.3673** | **0.3833** | **0.1816** |

### Key Experimental Takeaways

* **Best Overall Accuracy & End-to-End Speed (`U-Net SMP`):** Delivers the highest segmentation quality in both clear highway (`0.5205 IoU`, `0.9822 Geometric F1`) and heavy rain (`0.8254 IoU`, `0.9804 Geometric F1`), while leading end-to-end throughput on GPU (**`7.41 ms` / `134.9 FPS`**) and CPU (**`47.59 ms` / `21.0 FPS`**).

* **Major Generalization Gain from Unified 30% ROI (`Custom U-Net`):** Removing the upper 30% sky/foliage and training at `512×256` boosts Custom U-Net's heavy-rain performance from `0.0576` to **`0.8037 IoU`** (`0.9742 Geometric F1`), nearly matching U-Net SMP in accuracy while remaining ~`3.9×` slower end-to-end on GPU (`28.76 ms`) due to full-resolution early convolutions without stride downsampling.

* **Forward Speed vs. Anchor Limitations (`UFLD v2`):** Achieves the fastest pure network forward pass on both GPU (**`4.71 ms`**) and CPU (**`44.93 ms`**), but incurs ~`11.6 ms` of CPU postprocessing to decode row/column anchor expectations and rasterize polylines (`16.36 ms` E2E on GPU). Unfreezing the backbone and training 100 epochs from ImageNet weights more than doubled performance in heavy rain (`0.1387 IoU` / `0.3673 Geometric F1`), though it remains behind dense segmentation models due to the small training split (1,600 frames vs. 85.2M head parameters), automatic labeling noise on dashed markings, and inability to represent transverse stop lines.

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

### 2. Real-Time Inference in CARLA (CARLA Active)

1. Start the CARLA server:
   ```bash
   ./init_carla.sh
   ```
2. (Optional) Source the ROS 2 environment if 3D point cloud publishing is required:
   ```bash
   source /opt/ros/humble/setup.bash
   ```
3. Run the desired perception pipeline:
   ```bash
   python3 src/deepL/inference_unet.py
   python3 src/deepL/inference_unet_smp.py
   python3 src/deepL/inference_ufld_v2.py
   ```
4. Stop CARLA and release GPU memory before running training or offline evaluation:
   ```bash
   ./close_carla.sh
   ```

### 3. Training, Quality Evaluation & Latency Benchmarking (CARLA Closed)

1. Train Custom U-Net (`FP16`) and U-Net SMP (`ResNet-18` with 30% ROI `512×256` and `BCE + Dice Loss`):
   ```bash
   python3 src/deepL/train_unet.py
   python3 src/deepL/train_unet_smp.py
   ```
2. Convert the CARLA dataset to TuSimple format (`30% ROI`) and train UFLD v2 (100 epochs from ImageNet backbone, optional `--fp16`):
   ```bash
   python3 src/deepL/prepare_tusimple_dataset.py
   python3 src/deepL/prepare_tusimple_v2.py
   python3 src/deepL/train_ufld_v2.py --epochs 100
   ```
3. Run the offline multi-scenario quality evaluation (updates CSV tables, PDF charts, and 4-panel TP/FP/FN visual overlays in `plots/`):
   ```bash
   python3 src/evaluation/evaluate_models.py eval_dataset_town04_clear
   python3 src/evaluation/evaluate_models.py eval_dataset_town05_wet
   ```
4. Compare the previous TuSimple fine-tuned UFLD v2 checkpoint against the 100-epoch ImageNet model:
   ```bash
   python3 src/evaluation/compare_ufld_v2.py
   ```
5. Run the synchronized GPU & CPU latency benchmark (generates `plots/metricas_latencia.csv` and `plots/comparativa_latencia.pdf`):
   ```bash
   python3 src/evaluation/benchmark_latency.py
   ```

## Academic Context

This repository contains the source code for a Bachelor's Thesis in Robotics Software Engineering, developed at Universidad Rey Juan Carlos.
