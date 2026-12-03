#!/usr/bin/env bash
# ==============================================================================
# setup_pi.sh — Beginner-Friendly Setup for Raspberry Pi 3 Model B+
# Target Hardware: Raspberry Pi 3B+ (BCM2837B0, Quad Cortex-A53, 1 GB RAM)
# Target OS      : Raspberry Pi OS 64-bit (aarch64) with Desktop
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "========================================================================"
echo "   Peoplx Crowd Estimation — Raspberry Pi 3B+ Automated Setup"
echo "========================================================================"

# 1. Check CPU architecture (must be 64-bit ARM / aarch64)
ARCH="$(uname -m)"
echo "[1/7] Checking system architecture: $ARCH"
if [[ "$ARCH" != "aarch64" && "$ARCH" != "arm64" ]]; then
    echo ""
    echo "[ERROR] Unsupported architecture '$ARCH'."
    echo "PyTorch and ARM64 wheels require Raspberry Pi OS (64-bit / aarch64)."
    echo "Please flash Raspberry Pi OS (64-bit) with Desktop onto your 32 GB microSD card."
    exit 1
fi

# 2. Check Python version (>= 3.9 recommended)
echo "[2/7] Checking Python version..."
if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 is not installed. Run: sudo apt update && sudo apt install -y python3"
    exit 1
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 9)))')"
echo "      Detected Python $PY_VER"
if [[ "$PY_OK" != "1" ]]; then
    echo "[ERROR] Python 3.9+ is required (found Python $PY_VER)."
    exit 1
fi

# 3. Check available RAM & Swap (crucial for 1 GB RAM Raspberry Pi 3B+)
echo "[3/7] Checking RAM and Swap memory..."
TOTAL_RAM_MB="$(free -m | awk '/^Mem:/ {print $2}')"
TOTAL_SWAP_MB="$(free -m | awk '/^Swap:/ {print $2}')"
echo "      Total RAM: ${TOTAL_RAM_MB} MB | Active Swap: ${TOTAL_SWAP_MB} MB"

if [[ "$TOTAL_RAM_MB" -le 1200 && "$TOTAL_SWAP_MB" -lt 1024 ]]; then
    echo ""
    echo "[WARNING] Raspberry Pi 3B+ has ~1 GB RAM and currently <1024 MB swap."
    echo "          Installing PyTorch/Ultralytics wheels without >=1024 MB swap can freeze."
    echo "          Recommended fix (takes 10 seconds):"
    echo "            sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile"
    echo "            sudo systemctl restart dphys-swapfile"
    echo ""
    read -r -p "Continue setup now? (y/N): " RESP || RESP="n"
    if [[ ! "$RESP" =~ ^[Yy]$ ]]; then
        echo "Setup paused. Increase swap above, then run ./setup_pi.sh again."
        exit 1
    fi
fi

# 4. Install required Raspberry Pi OS APT packages (Tkinter GUI + OpenCV libs)
echo "[4/7] Installing Raspberry Pi OS system libraries (requires sudo)..."
sudo apt update
sudo apt install -y \
    python3-venv \
    python3-dev \
    python3-pip \
    python3-tk \
    python3-pil \
    python3-pil.imagetk \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libopenblas0

# 5. Create virtual environment inheriting system site-packages (for Tkinter access)
echo "[5/7] Creating Python virtual environment in ./venv ..."
if [[ ! -d "$PROJECT_DIR/venv" ]]; then
    python3 -m venv --system-site-packages "$PROJECT_DIR/venv"
fi
# shellcheck source=/dev/null
source "$PROJECT_DIR/venv/bin/activate"

python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# 6. Install ARM64 CPU dependencies cleanly (use --no-cache-dir to protect 32 GB SD & 1 GB RAM)
echo "[6/7] Installing CPU-only PyTorch, OpenCV, Pandas, Ultralytics, and NCNN..."
echo "      (This may take several minutes on Raspberry Pi 3B+ — please wait...)"

if ! pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu; then
    echo "[Notice] PyTorch CPU index fallback triggered; trying default PyPI aarch64 wheels..."
    pip install --no-cache-dir torch torchvision
fi

if ! pip install --no-cache-dir -r "$PROJECT_DIR/requirements-pi.txt"; then
    echo ""
    echo "[ERROR] Dependency installation failed."
    echo "Troubleshooting tips for Raspberry Pi 3B+:"
    echo "  1. Ensure Swap size is set to 2048 MB (/etc/dphys-swapfile)."
    echo "  2. Check free disk space with 'df -h'."
    echo "  3. Retry: source venv/bin/activate && pip install --no-cache-dir -r requirements-pi.txt"
    exit 1
fi

# Verify core imports
echo "      Verifying installed libraries..."
python3 - <<'PYEOF'
import cv2, numpy, pandas, torch, ultralytics
print(f"      OpenCV: {cv2.__version__} | NumPy: {numpy.__version__} | Pandas: {pandas.__version__}")
print(f"      PyTorch: {torch.__version__} (CUDA: {torch.cuda.is_available()}) | Ultralytics: {ultralytics.__version__}")
try:
    import ncnn
    print("      NCNN runtime: Available")
except Exception as exc:
    print(f"      NCNN runtime: Not available ({exc}) — PyTorch CPU fallback ready")
try:
    import tkinter
    print("      Tkinter GUI: Available")
except Exception as exc:
    print(f"      Tkinter GUI: Unavailable ({exc})")
PYEOF

# 7. Ensure dataset/output/models dirs & pre-download YOLOv8n weights for offline use
echo "[7/7] Preparing directories and downloading YOLOv8n weights for offline operation..."
mkdir -p "$PROJECT_DIR/models" "$PROJECT_DIR/dataset/low_density" "$PROJECT_DIR/dataset/medium_density" "$PROJECT_DIR/dataset/high_density" "$PROJECT_DIR/output"

if [[ ! -f "$PROJECT_DIR/models/yolov8n.pt" ]]; then
    python3 - <<'PYEOF'
from pathlib import Path
import shutil
from ultralytics import YOLO

YOLO("yolov8n.pt")
src = Path("yolov8n.pt")
dst = Path("models/yolov8n.pt")
if src.exists() and not dst.exists():
    shutil.move(str(src), str(dst))
print("[Setup] Saved pretrained weights to models/yolov8n.pt")
PYEOF
else
    echo "      Found existing models/yolov8n.pt"
fi

chmod +x "$PROJECT_DIR/run_pi.sh" 2>/dev/null || true

echo ""
echo "========================================================================"
echo "   SETUP COMPLETE FOR RASPBERRY PI 3B+!"
echo "========================================================================"
echo "Next steps:"
echo "  1. Place images (.jpg/.jpeg/.png) into dataset/low_density, medium_density, high_density"
echo "  2. Launch Desktop GUI : ./run_pi.sh --gui"
echo "  3. Or run CLI directly: ./run_pi.sh --cli"
echo "========================================================================"
