# Peoplx — Integrated Crowd Estimation System (Raspberry Pi 3B+ Flask Dashboard + GPIO)

A low-cost, modular crowd estimation system using **YOLOv8n**, **OpenCV**, **Flask**, **SQLite**, and **Raspberry Pi GPIO** hardware. Built specifically for a **Raspberry Pi 3 Model B+** (**1 GB RAM**, **32 GB microSD**) running **Raspberry Pi OS 32-bit with Desktop** (and also compatible with 64-bit Desktop & Windows PCs).

> [!NOTE]
> **Hardware Pin Mapping (Confirmed Against Circuit Diagram)**:
> All GPIO BCM pin numbers in [`config.py`](config.py) match the physical **Raspberry Pi 3 Model B+** circuit schematic (`NEXT = GPIO 17`, `PREV = GPIO 27`, `Green LED = GPIO 22`, `Red LED = GPIO 23`, `0.96" I2C OLED SSD1306 = SDA GPIO 2 / SCL GPIO 3 @ 0x3C`).
> When running on Windows/PC without Raspberry Pi GPIO hardware, `GPIOController` falls back cleanly to safe simulation mode automatically.

---

## Table of Contents
1. [Project Architecture](#1-project-architecture)
2. [Hardware & OS Compatibility (32-bit vs. 64-bit)](#2-hardware--os-compatibility-32-bit-vs-64-bit)
3. [Installation Procedure](#3-installation-procedure)
4. [Running the Integrated Flask Server & Dashboard](#4-running-the-integrated-flask-server--dashboard)
5. [Accessing Offline on Local Wi-Fi or Mobile Hotspot](#5-accessing-offline-on-local-wi-fi-or-mobile-hotspot)
6. [Using the Dashboard & Sample Images](#6-using-the-dashboard--sample-images)
7. [GPIO Pin Mapping (BCM Numbering)](#7-gpio-pin-mapping-bcm-numbering)
8. [Physical Switches, LED State Machine & Display Behavior](#8-physical-switches-led-state-machine--display-behavior)
9. [Preserved Offline CLI, Evaluation & Optimization Tools](#9-preserved-offline-cli-evaluation--optimization-tools)
10. [Automated Testing](#10-automated-testing)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Project Architecture

The Raspberry Pi acts simultaneously as the Flask web server, crowd estimation engine, local storage device, and GPIO hardware controller through a thread-safe **single source of truth (`AppStateManager`)**:

```text
   Laptop / Phone Browser (Local Wi-Fi / Hotspot)
             |  HTTP REST + Polling (2s)
             v
  +-----------------------+       Single Worker        +--------------------------+
  | Flask Web App (app.py)| --->  DetectionService --->| PersonDetector (CPU)     |
  | routes.py & api.py    |       (1 job at a time)    | - OpenCV DNN (.onnx)     |
  +-----------------------+                            | - NCNN (*_ncnn_model/)   |
             |                                         | - PyTorch CPU (.pt)      |
             v                                         +--------------------------+
  +-----------------------+       Observer Sync        +--------------------------+
  |   AppStateManager     | -------------------------> | HardwareManager          |
  | (Sample idx, Status,  | <------------------------- | - NEXT/PREV Buttons      |
  |  Count, Upload, Error)|   Button Press Callbacks   | - Green/Red Status LEDs  |
  +-----------------------+                            | - Display Driver (LCD)   |
             |                                         +--------------------------+
             v
  +----------------------------------------------------+
  | Local Storage (data/samples, uploads, processed,   |
  | SQLite history DB in data/history/peoplx_history.db)|
  +----------------------------------------------------+
```

### Repository Layout
```text
Peoplx/
├── app.py                     # Integrated entry point (Flask + Detection Worker + GPIO)
├── config.py                  # Centralized paths, YOLO defaults (320x320), & GPIO BCM pin table
├── setup_pi.sh                # Architecture-aware Raspberry Pi setup script (32-bit & 64-bit)
├── run_pi.sh                  # Launch script starting the Flask + GPIO system on port 5000
├── requirements-pi.txt        # Raspberry Pi dependencies (no CUDA)
├── requirements.txt           # PC / Windows dependencies
├── src/
│   ├── detector.py            # PersonDetector (OpenCV DNN ONNX, NCNN, and PyTorch CPU)
│   ├── image_processor.py     # Safe OpenCV load, bounding-box draw, crowd count badge, save
│   ├── evaluate.py / evaluator.py  # MAE / MAPE accuracy evaluation
│   ├── optimize.py            # Sequential grid-search benchmark
│   ├── main.py                # CLI batch folder pipeline
│   └── utils.py               # Directory setup, Peak RAM & telemetry, CSV export
├── hardware/
│   ├── gpio_controller.py     # Safe gpiozero abstraction + simulation fallback + cleanup
│   ├── button_controller.py   # NEXT/PREV push button debounce & callback controller
│   ├── led_controller.py      # Deterministic Green/Red LED state machine
│   ├── display_controller.py  # Configurable display driver (Simulation / I2C LCD 16x2 / OLED)
│   └── hardware_manager.py    # Coordinates GPIO lifecycle & AppStateManager synchronization
├── web/
│   ├── routes.py / api.py     # Web pages & JSON REST API
│   ├── services/              # state_manager, detection_service, image_service, history_service, system_service
│   ├── templates/             # VS Code dark UI HTML templates
│   └── static/                # VS Code dark CSS (#1E1E1E, #252526) & vanilla JS
├── data/
│   ├── samples/               # 8 preloaded offline crowd sample images
│   ├── uploads/               # Validated uploaded images
│   ├── processed/             # Annotated output images
│   └── history/               # Lightweight SQLite DB (peoplx_history.db)
└── tests/                     # Automated pytest suite (mocked GPIO & detector supported)
```

---

## 2. Hardware & OS Compatibility (32-bit vs. 64-bit)

### Critical Note for Raspberry Pi OS 32-bit (`armv7l`)
- **PyTorch (`torch`) and Ultralytics Compatibility**: Meta does **not** publish official precompiled PyTorch wheels for **32-bit ARM (`armv7l` / `armhf`)**. Attempting `pip install torch ultralytics` on 32-bit Raspberry Pi OS will fail or stall trying to compile from source on 1 GB RAM.
- **Peoplx Solution for 32-bit Raspberry Pi OS**: Peoplx natively includes an **OpenCV DNN ONNX backend (`cv2.dnn.readNetFromONNX`)** inside `src/detector.py`. On 32-bit Raspberry Pi OS, OpenCV is installed cleanly via APT / `piwheels` (`python3-opencv`), requiring **zero PyTorch and zero Ultralytics runtime** on the Pi! You simply export `yolov8n.pt` to `models/yolov8n.onnx` once on your PC/laptop and copy that single `~6 MB` `.onnx` file to the Raspberry Pi.
- **On 64-bit Raspberry Pi OS (`aarch64`)**: Official CPU PyTorch (`aarch64`) and NCNN wheels can be installed natively via `setup_pi.sh`, so `.pt`, `.onnx`, and NCNN all work.

---

## 3. Installation Procedure

### Step 1: Prepare Swap Space on Raspberry Pi 3B+ (1 GB RAM)
On a 1 GB RAM Raspberry Pi 3B+, increase swap to 2048 MB before installing Python packages:
```bash
sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
sudo systemctl restart dphys-swapfile
free -h
```

### Step 2: Clone & Run `setup_pi.sh` on Raspberry Pi 3B+
```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/Smr123-ddca/Peoplx.git
cd Peoplx
chmod +x setup_pi.sh run_pi.sh
./setup_pi.sh
```

### Step 3: Export `yolov8n.onnx` on PC (Required for 32-bit Raspberry Pi OS!)
On your **Windows/Mac/Linux laptop** (where `ultralytics` runs):
```bash
pip install ultralytics onnx onnxslim
yolo export model=models/yolov8n.pt format=onnx imgsz=320 simplify=True opset=12
```
Copy `models/yolov8n.onnx` onto your Raspberry Pi inside `Peoplx/models/yolov8n.onnx` (via USB drive or `scp`).

### PC / Windows Installation (Development)
```powershell
git clone https://github.com/Smr123-ddca/Peoplx.git
cd Peoplx
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 4. Running the Integrated Flask Server & Dashboard

On the Raspberry Pi (runs with confirmed BCM pins + `0.96" SSD1306 I2C OLED @ 0x3C` enabled automatically):
```bash
./run_pi.sh

# Optional: force simulation mode (if breadboard is disconnected):
PEOPLX_HARDWARE_MODE=simulation ./run_pi.sh
```

On Windows / PC:
```powershell
python app.py
```

The server binds `0.0.0.0:5000` with `use_reloader=False` (preventing duplicate GPIO/worker processes on 1 GB RAM) and prints both local and LAN URLs in the terminal.

---

## 5. Accessing Offline on Local Wi-Fi or Mobile Hotspot

No internet connection is needed once setup & model weights (`yolov8n.onnx` or `yolov8n.pt`) are present:

1. Turn on a **Mobile Hotspot** on your phone (or connect both your laptop/phone and Raspberry Pi 3B+ to the same local Wi-Fi router).
2. On the Raspberry Pi terminal, check its IP address:
   ```bash
   hostname -I
   ```
   *(Example output: `192.168.43.105`)*
3. Launch the server on the Pi:
   ```bash
   ./run_pi.sh
   ```
4. Open Chrome/Safari on your **laptop or phone** and navigate to:
   ```text
   http://192.168.43.105:5000
   ```
5. Every image you upload is validated, processed locally on the Raspberry Pi CPU, stored in `data/uploads/` and `data/processed/`, logged to SQLite (`data/history/peoplx_history.db`), and reflected simultaneously on the web dashboard and physical GPIO circuit!

---

## 6. Using the Dashboard & Sample Images

The dark developer-style dashboard includes five working sections:
- **Dashboard (`/`)**: Live `ONLINE` / `PROCESSING` / `ERROR` status, current crowd count, duration, CPU & RAM usage, GPIO/display mirror, quick upload dropzone, and latest side-by-side comparison.
- **Image Processing (`/processing`)**: Drag-and-drop or browse upload (`.jpg`, `.jpeg`, `.png`, max 10 MB, invalid/fake files rejected), configurable confidence (`0.15`, `0.25`, `0.35`) & input size (`320`, `416`, `640`), clear/reset, and annotated bounding-box output viewer.
- **Sample Images (`/samples`)**: 8 local preloaded images in `data/samples/` with thumbnails, **PREV / NEXT** buttons synced bidirectionally with physical GPIO switches, and **Process Sample**.
- **History (`/history`)**: SQLite log displaying image preview thumbnails, source type (`upload` or `sample`), estimated count, duration, status, and explicit **Clear DB Log** / **Clear History & Stored Files** buttons.
- **Hardware Status (`/hardware`)**: Live GPIO mode, BCM pin table, physical button press counters + virtual button simulation triggers, Green/Red LED indicators, and real-time LCD output mirror.

---

## 7. GPIO Pin Mapping (BCM Numbering)

All GPIO pins are defined centrally inside [`config.py`](config.py) (`GPIOConfig`), matching the supplied circuit diagram:

| Component | BCM Pin | Physical Header Pin | Configuration | Electrical Notes | Status |
|---|:---:|:---:|---|---|---|
| **NEXT Push Button** | `GPIO 17` | Pin 11 | Input (Internal Pull-Up) | Active-LOW switch between Pin 11 and GND (`0.20s` debounce) | **CONFIRMED** |
| **PREV Push Button** | `GPIO 27` | Pin 13 | Input (Internal Pull-Up) | Active-LOW switch between Pin 13 and GND (`0.20s` debounce) | **CONFIRMED** |
| **Green LED (Success)** | `GPIO 22` | Pin 15 | Digital Output | Anode via series resistor to Pin 15; cathode to GND | **CONFIRMED** |
| **Red LED (Error)** | `GPIO 23` | Pin 16 | Digital Output | Anode via series resistor to Pin 16; cathode to GND | **CONFIRMED** |
| **0.96" I2C OLED (SSD1306 128x64)** | `GPIO 2` (SDA), `GPIO 3` (SCL) | Pin 1 (3V3), Pin 6 (GND), Pin 3 (SDA), Pin 5 (SCL) | I2C Bus 1 (`0x3C`) | `VCC` -> Pin 1 (3.3V), `GND` -> Pin 6 (GND), `SDA` -> Pin 3, `SCL` -> Pin 5 | **CONFIRMED** |

Override any pin cleanly without editing code using environment variables (`PEOPLX_PIN_NEXT`, `PEOPLX_PIN_PREV`, `PEOPLX_PIN_GREEN_LED`, `PEOPLX_PIN_RED_LED`, `PEOPLX_I2C_ADDR`, or `PEOPLX_HARDWARE_MODE=simulation`).

---

## 8. Physical Switches, LED State Machine & Display Behavior

### Button Behavior (`hardware/button_controller.py`)
- **NEXT Button (`GPIO 17`)**: Advances `selected_sample_index` forward (`(idx + 1) % N`), updates the web dashboard and OLED display cleanly, and **never starts duplicate inference jobs** while processing.
- **PREV Button (`GPIO 27`)**: Moves `selected_sample_index` backward cleanly.
- Both physical buttons and web **NEXT/PREV** buttons mutate the exact same `AppStateManager` state.

### LED Status State Machine (`hardware/led_controller.py`)
| System State | Green LED (`GPIO 22`) | Red LED (`GPIO 23`) | Meaning |
|---|:---:|:---:|---|
| `IDLE` | OFF | OFF | Startup / ready |
| `PROCESSING` | OFF | OFF | Active YOLOv8n inference |
| `SUCCESS` | **ON** | OFF | Processing completed successfully |
| `ERROR` | OFF | **ON** | Invalid image, runtime error, or I/O failure |
| `SHUTDOWN` | OFF | OFF | Clean exit / SIGINT / SIGTERM cleanup |

### 0.96" SSD1306 OLED Display Behavior (`hardware/display_controller.py`)
Renders four compact monochrome lines directly matching the circuit diagram (`128x64` over I2C `0x3C` using `smbus2` + `Pillow`), and mirrors them live in `/hardware`:
```text
CROWD COUNTER
IMG: 1/8 sample_01
STS: DONE
CNT: 8
```

Ensure I2C is enabled (`sudo raspi-config` -> *Interface Options* -> *I2C*; `setup_pi.sh` runs this automatically) and confirm the OLED address with `i2cdetect -y 1`.

---

## 9. Preserved Offline CLI, Evaluation & Optimization Tools

All existing evaluation and dataset tools remain intact:
```bash
# Batch folder CLI processing:
./run_pi.sh --cli

# Ground-truth MAE / MAPE accuracy evaluation:
./run_pi.sh --eval

# Sequential low-RAM optimization sweep:
source venv/bin/activate && python3 src/optimize.py
```

---

## 10. Automated Testing

The automated test suite mocks hardware GPIO and inference devices so **no physical Raspberry Pi or GPIO pins are required to run tests**:

```bash
# PC / Raspberry Pi:
pytest tests/ -v
```

Tests verify:
- Flask routes (`/`, `/processing`, `/samples`, `/history`, `/hardware`, `/api/status`)
- Upload security validation (JPG/JPEG/PNG enforcement, fake binary rejection, empty/oversize check, path traversal prevention)
- Single-worker job serialization (`409 Conflict` when busy) & SQLite history logging/clearing
- Physical/web `NEXT`/`PREV` button synchronization, debounce suppression, LED state transitions (`IDLE` -> `PROCESSING` -> `SUCCESS` / `ERROR` -> `SHUTDOWN`), and safe unconfirmed-pin simulation lock
- OpenCV DNN ONNX, NCNN, and PyTorch CPU person detection filtering + existing evaluator/pipeline checks

---

## 11. Troubleshooting

| Problem | Cause | Solution |
|---|---|---|
| **Can't access dashboard from phone/laptop** | Different network or firewall | Confirm Pi and phone share the same hotspot; run `hostname -I` and connect to `http://<PI-IP>:5000`. |
| **32-bit OS fails to load `.pt` weights** | Official PyTorch wheels do not exist for `armv7l` | Export `models/yolov8n.onnx` on PC (`yolo export model=yolov8n.pt format=onnx imgsz=320 simplify=True opset=12`) and place it in `models/`. |
| **Pi freezes under load (`Killed`)** | 1 GB RAM full | Ensure 2048 MB swap (`CONF_SWAPSIZE=2048`), close Chromium/heavy desktop apps, and keep `--imgsz 320`. |
| **Physical buttons/LEDs don't respond** | Safety lock active (`PIN_MAPPING_CONFIRMED=False`) | Verify your wiring against `config.py`, then start with `PEOPLX_GPIO_CONFIRMED=1 ./run_pi.sh`. |
| **LCD remains blank** | I2C disabled or wrong address (`0x27` vs `0x3F`) | Enable I2C in `raspi-config`, check address via `i2cdetect -y 1`, and set `PEOPLX_I2C_ADDR`. |

---

## Hardware Verification Status Note
All web routes, SQLite persistence, upload security checks, detection pipelines, and GPIO/LED/display state synchronization have been verified via automated unit & integration tests on Windows using mocked GPIO hardware. **Physical deployment on the Raspberry Pi 3 Model B+ (32-bit Desktop OS, `models/yolov8n.onnx`, and real breadboard LEDs/buttons/display) remains to be tested on the physical device.**
