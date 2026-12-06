#!/usr/bin/env bash
# ==============================================================================
# run_pi.sh — Launcher for Peoplx Integrated Flask Dashboard + GPIO Hardware
# Default mode starts the integrated Flask web server on port 5000 (0.0.0.0)
# accessible from any laptop or phone on the same Wi-Fi network or hotspot.
#
# Usage:
#   ./run_pi.sh          -> Start integrated Flask + Hardware server
#   ./run_pi.sh --cli    -> Run legacy offline batch CLI pipeline (src/main.py)
#   ./run_pi.sh --eval   -> Run MAE / MAPE accuracy evaluation (src/evaluate.py)
#   ./run_pi.sh --gui    -> Run legacy local Tkinter desktop utility (src/gui.py)
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -d "$PROJECT_DIR/venv" ]]; then
    echo "[Notice] Virtual environment './venv' not found."
    echo "Please run setup first:  ./setup_pi.sh"
    if [[ -t 0 ]]; then
        read -r -p "Press Enter to exit..." _
    fi
    exit 1
fi

# shellcheck source=/dev/null
source "$PROJECT_DIR/venv/bin/activate"

# Optimize thread pool sizes for 4-core BCM2837B0 ARM Cortex-A53 (1 GB RAM)
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export ULTRALYTICS_OFFLINE=true

MODE="web"
EXTRA_ARGS=()

if [[ $# -gt 0 ]]; then
    case "$1" in
        --web)
            MODE="web"
            shift
            EXTRA_ARGS=("$@")
            ;;
        --cli)
            MODE="cli"
            shift
            EXTRA_ARGS=("$@")
            ;;
        --eval)
            MODE="eval"
            shift
            EXTRA_ARGS=("$@")
            ;;
        --gui)
            MODE="gui"
            shift
            EXTRA_ARGS=("$@")
            ;;
        *)
            MODE="web"
            EXTRA_ARGS=("$@")
            ;;
    esac
fi

if [[ "$MODE" == "cli" ]]; then
    python3 "$PROJECT_DIR/src/main.py" --imgsz 320 --conf 0.25 --backend auto "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
elif [[ "$MODE" == "eval" ]]; then
    python3 "$PROJECT_DIR/src/evaluate.py" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
elif [[ "$MODE" == "gui" ]]; then
    python3 "$PROJECT_DIR/src/gui.py"
else
    LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo '127.0.0.1')"
    echo "========================================================================"
    echo "  Starting Peoplx Dashboard on http://${LAN_IP}:5000"
    echo "  Open this URL from any laptop or phone on the same Wi-Fi / hotspot."
    echo "========================================================================"
    python3 "$PROJECT_DIR/app.py" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
fi
