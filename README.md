# Peoplx — Crowd Estimation on Raspberry Pi 3 Model B+ (YOLO + OpenCV)

A beginner-friendly, low-memory crowd estimation project using **YOLOv8n**, **OpenCV**, **Python**, and **Pandas**. Configured and optimized specifically for **CPU-only edge execution** on a **Raspberry Pi 3 Model B+** running **Raspberry Pi OS 64-bit with Desktop**.

> [!IMPORTANT]
> **Privacy & Detection Scope Notice**:
> This project performs **person detection** exclusively using COCO class ID `0` (`person`) on static images. It **does NOT perform facial recognition, personal identity tracking, video streaming, or cloud uploads**, and runs completely offline after initial setup.

---

## Table of Contents
1. [Target Hardware Specifications](#1-target-hardware-specifications)
2. [Project Overview & Architecture](#2-project-overview--architecture)
3. [Raspberry Pi 3B+ Optimizations Implemented](#3-raspberry-pi-3b-optimizations-implemented)
4. [Installation Procedure (Raspberry Pi OS 64-bit Desktop)](#4-installation-procedure-raspberry-pi-os-64-bit-desktop)
5. [Windows / PC Installation (Development & Model Export)](#5-windows--pc-installation-development--model-export)
6. [Downloading Model Weights & Optional NCNN Backend](#6-downloading-model-weights--optional-ncnn-backend)
7. [Adding Dataset Images](#7-adding-dataset-images)
8. [How to Execute the Program (GUI & CLI)](#8-how-to-execute-the-program-gui--cli)
9. [Viewing Outputs & Benchmark Metrics](#9-viewing-outputs--benchmark-metrics)
10. [Accuracy Evaluation & Parameter Optimization](#10-accuracy-evaluation--parameter-optimization)
11. [Verified Results vs. Edge Hardware Status](#11-verified-results-vs-edge-hardware-status)
12. [Known Raspberry Pi 3B+ Hardware Limitations](#12-known-raspberry-pi-3b-hardware-limitations)
13. [Optional Camera Integration Architecture](#13-optional-camera-integration-architecture)
14. [Troubleshooting (Memory & Dependencies)](#14-troubleshooting-memory--dependencies)

---

## 1. Target Hardware Specifications

This repository is tailored specifically for the following deployment target:

| Component | Target Deployment Specification |
|---|---|
| **Board** | Raspberry Pi 3 Model B+ |
| **SoC / Processor** | Broadcom BCM2837B0, Quad-core ARM Cortex-A53 @ 1.4 GHz (ARM64 / `aarch64`) |
| **Memory (RAM)** | **1 GB LPDDR2 SDRAM** |
| **Storage** | 32 GB microSD card (recommended 2 GB swap file configured during setup) |
| **Operating System** | **Raspberry Pi OS 64-bit with Desktop** (Debian Bookworm / `aarch64`) |
| **Acceleration** | **CPU-only inference** (no NVIDIA GPU, no CUDA, no external NPU) |
| **Connectivity** | Internet needed once during `setup_pi.sh`; **fully offline operation afterward** |

---

## 2. Project Overview & Architecture

The application scans local density folders (`low_density/`, `medium_density/`, `high_density/`), detects visible human figures via pretrained YOLOv8n (`yolov8n.pt` or optional exported `yolov8n_ncnn_model/`), draws green bounding boxes with confidence percentages and a crowd count banner via OpenCV, saves annotated output images, and exports numerical metrics to CSV and JSON.

### Sequential Low-RAM Workflow

```text
Input Image (JPG/JPEG/PNG) -> OpenCV Load -> YOLOv8n CPU / NCNN Inference (320x320)
-> Filter COCO Class 0 (Person Only) -> Draw Boxes & Count Banner
-> Save Annotated Image & Release Image Memory (del + gc.collect) -> CSV & Benchmark JSON
```

### Repository Layout

```text
Peoplx/
├── dataset/
│   ├── low_density/               # Add low-crowd JPG/JPEG/PNG images here
│   ├── medium_density/            # Add medium-crowd JPG/JPEG/PNG images here
│   ├── high_density/              # Add high-crowd JPG/JPEG/PNG images here
│   └── ground_truth.csv           # Manual ground-truth person counts
├── models/                        # Pretrained yolov8n.pt & optional yolov8n_ncnn_model/
├── output/
│   ├── low_density/               # Annotated output images
│   ├── medium_density/            # Annotated output images
│   ├── high_density/              # Annotated output images
│   ├── crowd_estimation_results.csv
│   ├── accuracy_results.csv
│   ├── accuracy_summary.txt
│   ├── performance_benchmark.json
│   └── optimization_results.csv
├── src/
│   ├── main.py                    # Sequential pipeline orchestrator (--imgsz, --conf, --backend)
│   ├── detector.py                # PersonDetector (PyTorch CPU + optional NCNN backend)
│   ├── image_processor.py         # OpenCV safe load, bounding-box draw, save
│   ├── utils.py                   # Directory management, Peak RAM & hardware telemetry, CSV export
│   ├── evaluate.py / evaluator.py # MAE & MAPE evaluation tools
│   ├── optimize.py                # Low-RAM sequential parameter grid benchmark
│   └── gui.py                     # Lightweight Tkinter desktop launcher & previewer
├── tests/                         # Automated pytest suite (40 unit & integration tests)
├── setup_pi.sh                    # Automated Raspberry Pi 3B+ installer
├── run_pi.sh                      # Beginner double-click / CLI runner
├── requirements-pi.txt            # ARM64 CPU dependencies (no CUDA)
└── requirements.txt               # Windows / standard PC dependencies
```

---

## 3. Raspberry Pi 3B+ Optimizations Implemented

To run reliably inside **1 GB RAM** on an **ARM Cortex-A53** without crashing or freezing:

1. **Default `320x320` Resolution (`--imgsz 320`)**: Reduces neural network computation (FLOPs) by ~75% compared to `640x640`, lowering both CPU latency and peak tensor allocations while remaining configurable (`320`, `416`, `640`).
2. **Sequential Single-Image Processing + Explicit Garbage Collection**: Neither `src/main.py` nor `src/optimize.py` pre-loads the dataset into RAM. Only one image array is decoded at a time, raw image memory is deleted immediately after annotation (`del image`), annotated output is freed right after saving (`del annotated_image`), and `gc.collect()` reclaims OpenCV/NumPy buffers after every image.
3. **Single Model Initialization**: Model weights load once at startup (`torch.inference_mode()` enabled for zero gradient tracking overhead).
4. **Optional Lightweight NCNN Inference Backend (`--backend ncnn` / `auto`)**: Supports Tencent NCNN (`model.ncnn.param` + `model.ncnn.bin`) using ARM NEON CPU kernels without PyTorch runtime overhead when exported NCNN weights are present, while retaining full PyTorch CPU fallback (`--backend pytorch`).
5. **Lightweight Tkinter Desktop GUI (`src/gui.py`)**: Uses Python's built-in Tkinter (`python3-tk`) rather than heavy Electron/Qt/Streamlit web frameworks, running inference in an isolated subprocess so memory returns cleanly to the OS after each batch.
6. **Hardware Telemetry**: Records process **Peak RAM (MB)** via Linux standard-library `resource.getrusage()` cleanly alongside model loading time, steady-state latency, image size, and confidence threshold.

---

## 4. Installation Procedure (Raspberry Pi OS 64-bit Desktop)

### Step 1: Verify 64-bit Architecture (`aarch64`)
Open the Terminal on your Raspberry Pi 3B+ Desktop and check:
```bash
uname -m
python3 --version
```
`uname -m` **must print `aarch64`**. *(32-bit `armv7l` Raspberry Pi OS is unsupported by modern PyTorch `aarch64` wheels.)*

### Step 2: Expand Swap Memory (Crucial for 1 GB RAM)
With only 1 GB physical RAM, unpacking PyTorch and Ultralytics wheels can stall or trigger an Out-Of-Memory error unless swap space is increased temporarily/permanently to 2 GB (`2048 MB`):
```bash
sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
sudo systemctl restart dphys-swapfile
free -h
```

### Step 3: Clone Repository & Run Automated Setup
```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/Smr123-ddca/Peoplx.git
cd Peoplx
chmod +x setup_pi.sh run_pi.sh
./setup_pi.sh
```

What `setup_pi.sh` does automatically:
- Verifies `aarch64` architecture, Python 3.9+, and swap space.
- Installs required APT packages (`python3-venv`, `python3-dev`, `python3-pip`, `python3-tk`, `python3-pil`, `python3-pil.imagetk`, `libgl1`, `libglib2.0-0`, `libgomp1`, `libopenblas0`).
- Creates `./venv` using `--system-site-packages` (allowing Tkinter inside the venv).
- Installs CPU-only `torch` and `torchvision`, plus `requirements-pi.txt` with `--no-cache-dir` (conserving your 32 GB microSD card).
- Pre-downloads `models/yolov8n.pt` so the Pi works offline afterward.

*(If you prefer manual installation step by step instead of `./setup_pi.sh`:)*
```bash
sudo apt update && sudo apt install -y python3-venv python3-dev python3-pip python3-tk python3-pil.imagetk libgl1 libglib2.0-0 libgomp1 libopenblas0
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install --no-cache-dir --upgrade pip setuptools wheel
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements-pi.txt
```

---

## 5. Windows / PC Installation (Development & Model Export)

```powershell
git clone https://github.com/Smr123-ddca/Peoplx.git
cd Peoplx
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Downloading Model Weights & Optional NCNN Backend

### Standard PyTorch Weights (`models/yolov8n.pt`)
`./setup_pi.sh` downloads `models/yolov8n.pt` automatically. To download manually while connected to the internet:
```bash
source venv/bin/activate
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
mv yolov8n.pt models/yolov8n.pt
```

### Optional NCNN Model (Recommended for Faster Raspberry Pi 3B+ Execution)
NCNN provides faster ARM Cortex-A53 inference with lower memory usage than PyTorch. **Export on your PC** (faster and avoids Pi RAM limits), then copy the resulting folder into `Peoplx/models/` on your Raspberry Pi:

```bash
# Run on PC (or on Pi with 2048 MB swap):
yolo export model=models/yolov8n.pt format=ncnn imgsz=320
```
Copy `models/yolov8n_ncnn_model/` (containing `model.ncnn.param` and `model.ncnn.bin`) to `Peoplx/models/yolov8n_ncnn_model/` on the Raspberry Pi. When present and `ncnn` is installed, `--backend auto` selects NCNN automatically! If absent, it falls back seamlessly to PyTorch CPU (`models/yolov8n.pt`).

---

## 7. Adding Dataset Images

Place supported images (`.jpg`, `.jpeg`, `.png`) into any of the three density folders:
- `dataset/low_density/` — sparse scenes (e.g., 1–5 people)
- `dataset/medium_density/` — moderate groups (e.g., 6–20 people)
- `dataset/high_density/` — crowded scenes (20+ people)

Folders may be empty; empty categories are skipped safely without crashing.

---

## 8. How to Execute the Program (GUI & CLI)

### Option A: Beginner Desktop GUI (Recommended on Raspberry Pi OS Desktop)
Double-click **`run_pi.sh`** in Raspberry Pi File Manager and choose **"Execute"**, or run from terminal:
```bash
./run_pi.sh --gui
```
*(On Windows: `python src/gui.py`)*

Inside the GUI window you can:
1. Click **Open Dataset Folder** to add images.
2. Confirm Resolution (`320` default for Pi 3B+), Confidence (`0.25`), and Backend (`auto`).
3. Click **Run Crowd Estimation** and watch live per-image progress.
4. Click **Open Output Folder**, **View CSV Results**, or switch to the **Annotated Image Preview** tab.

### Option B: Command-Line Execution
```bash
# Run with Raspberry Pi 3B+ defaults (--imgsz 320, --conf 0.25, --backend auto)
./run_pi.sh --cli

# Or activate venv manually and customize parameters:
source venv/bin/activate
python3 src/main.py --imgsz 320 --conf 0.25 --backend auto

# Lower confidence threshold (0.15) to detect more people in dense crowds:
python3 src/main.py --imgsz 320 --conf 0.15

# Force PyTorch CPU fallback or explicit NCNN backend:
python3 src/main.py --imgsz 320 --backend pytorch
python3 src/main.py --imgsz 320 --backend ncnn
```

---

## 9. Viewing Outputs & Benchmark Metrics

After running the pipeline, check the `output/` directory:
- **Annotated Images**: `output/low_density/`, `output/medium_density/`, `output/high_density/` — copies of your images with green person bounding boxes, confidence percentages, and a top-left `Crowd Count: N` banner. Original files in `dataset/` are never modified.
- **Per-Image Results CSV** (`output/crowd_estimation_results.csv`):
  Columns: `image_filename`, `dataset_category`, `detected_person_count`, `inference_time_seconds`, `image_width`, `image_height`, `processing_status`.
- **Hardware Performance Benchmark** (`output/performance_benchmark.json`):
  Records `hardware_platform`, `cpu_cores`, `backend_used`, `image_size`, `conf_threshold`, `images_processed`, `model_loading_seconds`, `warmup_inference_ms`, `steady_state_inference_ms`, `avg_inference_ms`, `total_pipeline_seconds`, and `peak_ram_mb`.

---

## 10. Accuracy Evaluation & Parameter Optimization

Compare YOLO predictions against manual human counts stored in `dataset/ground_truth.csv`:

```bash
# Run evaluation via launcher script:
./run_pi.sh --eval

# Or enter ground-truth counts interactively image-by-image:
source venv/bin/activate
python3 src/evaluate.py --interactive
```

Outputs saved:
- `output/accuracy_results.csv` (per-image predicted vs. actual counts, absolute error, percentage error)
- `output/accuracy_summary.txt` (overall & per-category MAE, MAPE, and recorded benchmark summary)

To run the sequential low-RAM parameter comparison across resolutions `[320, 416, 640]` and confidences `[0.15, 0.25, 0.35]`:
```bash
python3 src/optimize.py
```

---

## 11. Verified Results vs. Edge Hardware Status

> [!NOTE]
> **Hardware Attribution Notice**: All actual benchmark timings and accuracy metrics listed below were measured on a **Windows 11 x86_64 PC CPU** across the 38-image dataset (`14` low, `11` medium, `13` high density; ground-truth average = `17.16` people/image). **Physical Raspberry Pi 3B+ runtime latency and RAM measurements have NOT been recorded yet** and must be measured directly on the Pi 3B+ hardware after setup.

### Measured Windows PC Results (`output/optimization_results.csv`, YOLOv8n PyTorch CPU)

| Config (`conf`, `imgsz`) | MAE (people) | MAPE (%) | Avg Pred Count | Total Detections | Windows CPU Avg Latency | Notes |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `0.25`, `320` *(Pi 3B+ Default)* | 10.76 | 52.70% | 6.45 | 245 | 413.0 ms | Lowest RAM & fast scaling, misses small distant figures |
| `0.15`, `320` | 9.45 | 45.44% | 7.87 | 299 | 455.3 ms | Improves recall at `320x320` |
| `0.15`, `416` | 7.58 | 36.46% | 9.89 | 376 | 351.1 ms | Balanced intermediate resolution |
| `0.25`, `640` *(Baseline)* | 6.66 | 31.88% | 10.71 | 407 | 880.1 ms | Baseline full-dataset measurement |
| `0.15`, `640` *(Best Accuracy)* | **5.05** | **24.13%** | 13.05 | 496 | 447.0 ms | Best accuracy (+24.17% MAE improvement vs baseline), higher RAM/compute cost |

---

## 12. Known Raspberry Pi 3B+ Hardware Limitations

1. **Tight 1 GB RAM Ceiling**: Raspberry Pi OS 64-bit Desktop uses ~350–450 MB at idle. Avoid running a web browser simultaneously with YOLO inference, and keep swap at 2048 MB (`CONF_SWAPSIZE=2048`).
2. **Slower Cortex-A53 CPU Throughput**: The 1.4 GHz ARM Cortex-A53 has much lower vector throughput than modern desktop CPUs or Pi 4/Pi 5 cores. Expect multi-second inference per image at `640x640`; use default `--imgsz 320` or export `yolov8n_ncnn_model/`.
3. **Thermal Throttling**: Under sustained batch processing, the BCM2837B0 SoC throttles around 80°C. Use a small aluminum heatsink (and ideally a 5V fan) on the SoC.
4. **Occlusion in Dense Crowds**: General person detectors undercount tightly packed crowds where torsos and legs are obscured.
5. **Hardware Testing Status**: Compatibility adjustments (`imgsz=320`, sequential `gc.collect()`, `ncnn` backend, `setup_pi.sh`) have been verified via unit tests and code inspection; live on-device verification must be executed on the physical Raspberry Pi 3B+.

---

## 13. Optional Camera Integration Architecture

Although this project strictly targets **static image processing**, `PersonDetector.detect(image)` in [`src/detector.py`](src/detector.py) accepts any standard OpenCV BGR `numpy.ndarray` directly in memory without requiring disk files. A Raspberry Pi Camera Module (`picamera2`) or USB webcam (`cv2.VideoCapture`) could be added cleanly in the future as a separate input script feeding captured frames into `detector.detect(frame)` and `draw_detections(frame, ...)` without rewriting the core detector or evaluator modules.

---

## 14. Troubleshooting (Memory & Dependencies)

| Issue | Likely Cause | Fix |
|---|---|---|
| **Pi freezes or `Killed` during `pip install`** | 1 GB RAM exhausted while unpacking wheels | Increase swap to `2048 MB` (Step 2) and pass `--no-cache-dir` to pip. |
| **`No matching distribution found for torch`** | Running 32-bit (`armv7l`) Raspberry Pi OS | Flash **64-bit** Raspberry Pi OS (`uname -m` must be `aarch64`). |
| **`No module named 'tkinter'`** | Missing system Tk bindings | Run `sudo apt install -y python3-tk python3-pil.imagetk` and ensure `venv` uses `--system-site-packages`. |
| **`libGL.so.1: cannot open shared object file`** | Missing OpenCV desktop library | Run `sudo apt install -y libgl1 libglib2.0-0`. |
| **`Model weights file not found` offline** | `models/yolov8n.pt` wasn't downloaded while online | Temporarily connect to Wi-Fi and run `./setup_pi.sh` or copy `yolov8n.pt` into `models/` via USB drive. |
| **`NCNN backend requested... not found`** | `yolov8n_ncnn_model/` hasn't been exported yet | Run with `--backend pytorch` or export NCNN weights on PC (`yolo export model=yolov8n.pt format=ncnn imgsz=320`). |
| **How to run automated tests** | Verify setup after installation | `source venv/bin/activate && pip install pytest && pytest tests/ -v` |
