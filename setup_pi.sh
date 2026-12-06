#!/usr/bin/env bash
# ==============================================================================
# setup_pi.sh — Architecture-Aware Installer for Raspberry Pi 3 Model B+
# Supports:
#   - Raspberry Pi OS 32-bit with Desktop (armv7l -> OpenCV DNN ONNX backend)
#   - Raspberry Pi OS 64-bit with Desktop (aarch64 -> PyTorch/NCNN/ONNX DNN)
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "========================================================================"
echo "   Peoplx — Raspberry Pi 3 Model B+ Integrated Setup"
echo "========================================================================"

ARCH="$(uname -m)"
OS_INFO="$(grep '^PRETTY_NAME=' /etc/os-release 2>/dev/null | cut -d= -f2- | tr -d '"' || echo 'Linux')"
echo "[1/7] System Architecture : $ARCH"
echo "      Operating System    : $OS_INFO"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 is not installed. Run: sudo apt update && sudo apt install -y python3"
    exit 1
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 9)))')"
echo "[2/7] Python Version      : $PY_VER"
if [[ "$PY_OK" != "1" ]]; then
    echo "[ERROR] Python 3.9+ is required (found Python $PY_VER)."
    exit 1
fi

TOTAL_RAM_MB="$(free -m | awk '/^Mem:/ {print $2}')"
TOTAL_SWAP_MB="$(free -m | awk '/^Swap:/ {print $2}')"
echo "[3/7] Memory Check        : ${TOTAL_RAM_MB} MB RAM | ${TOTAL_SWAP_MB} MB Swap"

if [[ "$TOTAL_RAM_MB" -le 1200 && "$TOTAL_SWAP_MB" -lt 1024 ]]; then
    echo ""
    echo "[WARNING] Raspberry Pi 3B+ has 1 GB RAM and currently <1024 MB swap."
    echo "          To prevent out-of-memory freezes during installation or inference:"
    echo "            sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile"
    echo "            sudo systemctl restart dphys-swapfile"
    echo ""
fi

echo "[4/7] Installing Raspberry Pi OS system packages (OpenCV, GPIO, I2C, Tkinter)..."
sudo apt update
sudo apt install -y \
    python3-venv \
    python3-dev \
    python3-pip \
    python3-opencv \
    python3-numpy \
    python3-pandas \
    python3-pil \
    python3-tk \
    python3-gpiozero \
    python3-rpi.gpio \
    python3-smbus \
    i2c-tools \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libopenblas0 || {
        echo "[Notice] Some optional APT packages (e.g. python3-rpi.gpio on newer releases) skipped; trying minimal core list..."
        sudo apt install -y python3-venv python3-pip python3-opencv python3-gpiozero python3-smbus libgl1 libglib2.0-0
    }

# Enable I2C interface cleanly on Raspberry Pi OS for 0.96" SSD1306 OLED
if command -v raspi-config >/dev/null 2>&1; then
    echo "      Enabling I2C interface (for 0.96\" SSD1306 OLED @ 0x3C)..."
    sudo raspi-config nonint do_i2c 0 2>/dev/null || true
fi

# Optional Bookworm lgpio factory package
sudo apt install -y python3-lgpio 2>/dev/null || true

echo "[5/7] Creating virtual environment (inheriting system APT packages cleanly)..."
if [[ ! -d "$PROJECT_DIR/venv" ]]; then
    python3 -m venv --system-site-packages "$PROJECT_DIR/venv"
fi
# shellcheck source=/dev/null
source "$PROJECT_DIR/venv/bin/activate"
python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

echo "[6/7] Installing Python dependencies..."
pip install --no-cache-dir Flask>=3.0.0 Werkzeug>=3.0.0 psutil>=5.9.0 smbus2>=0.4.3 gpiozero>=2.0

if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
    echo "      Detected 64-bit ARM64 ($ARCH): Installing CPU-only PyTorch, Ultralytics & NCNN..."
    if pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu; then
        pip install --no-cache-dir -r "$PROJECT_DIR/requirements-pi.txt"
        pip install --no-cache-dir "ultralytics>=8.0.0,<9.0.0" "ncnn>=1.0.20240410" || true
    else
        echo "[Notice] PyTorch CPU wheel install did not complete; OpenCV DNN ONNX backend remains ready."
        pip install --no-cache-dir -r "$PROJECT_DIR/requirements-pi.txt"
    fi
else
    echo ""
    echo "========================================================================"
    echo "   NOTICE: 32-BIT RASPBERRY PI OS ($ARCH) DETECTED"
    echo "========================================================================"
    echo "   Official PyTorch/Ultralytics pip wheels do NOT support 32-bit armv7l."
    echo "   Instead, Peoplx uses OpenCV DNN (cv2.dnn.readNetFromONNX) with prebuilt"
    echo "   Raspberry Pi OpenCV + GPIO libraries — ZERO PyTorch needed on the Pi!"
    echo ""
    echo "   REQUIRED ONE-TIME STEP ON YOUR PC/LAPTOP:"
    echo "     1. Run on PC:  yolo export model=models/yolov8n.pt format=onnx imgsz=320 simplify=True opset=12"
    echo "     2. Copy 'models/yolov8n.onnx' into '$PROJECT_DIR/models/yolov8n.onnx' on this Pi."
    echo "========================================================================"
    echo ""
    # Install pure-Python / piwheels packages only (skip PyTorch)
    pip install --no-cache-dir -r "$PROJECT_DIR/requirements-pi.txt" || true
fi

echo "[7/7] Preparing runtime storage directories..."
mkdir -p "$PROJECT_DIR/models" "$PROJECT_DIR/data/samples" "$PROJECT_DIR/data/uploads" "$PROJECT_DIR/data/processed" "$PROJECT_DIR/data/history"

python3 - <<'PYEOF'
import sys
for mod in ("flask", "cv2", "numpy", "pandas", "sqlite3", "gpiozero", "smbus2"):
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "built-in/ok")
        print(f"      [OK] {mod}: {ver}")
    except Exception as e:
        print(f"      [WARN] {mod}: {e}")
PYEOF

chmod +x "$PROJECT_DIR/run_pi.sh" 2>/dev/null || true

echo ""
echo "========================================================================"
echo "   SETUP COMPLETE!"
echo "========================================================================"
echo "Next steps:"
echo "  1. If on 32-bit OS, confirm 'models/yolov8n.onnx' is copied into models/."
echo "  2. Review BCM pin numbers in config.py before setting PEOPLX_GPIO_CONFIRMED=1."
echo "  3. Start Web Dashboard + Hardware Manager:  ./run_pi.sh"
echo "========================================================================"
