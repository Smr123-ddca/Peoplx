#!/usr/bin/env bash
# ==============================================================================
# run_pi.sh — Beginner-Friendly Launcher for Raspberry Pi 3 Model B+
# Usage:
#   ./run_pi.sh          -> Launches Desktop GUI (if Desktop active) or Pi 3B+ CLI
#   ./run_pi.sh --gui    -> Launches Desktop GUI
#   ./run_pi.sh --cli    -> Runs sequential detection (320x320, CPU, auto backend)
#   ./run_pi.sh --eval   -> Runs MAE / MAPE ground-truth evaluation
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Verify virtual environment exists
if [[ ! -d "$PROJECT_DIR/venv" ]]; then
    echo "[Notice] Virtual environment './venv' not found."
    echo "Please run setup first:  ./setup_pi.sh"
    if [[ -t 0 ]]; then
        read -r -p "Press Enter to exit..." _
    fi
    exit 1
fi

# Activate virtual environment
# shellcheck source=/dev/null
source "$PROJECT_DIR/venv/bin/activate"

# Tune thread counts for Quad-core ARM Cortex-A53 to reduce memory & thread contention
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export ULTRALYTICS_OFFLINE=true

MODE="auto"
EXTRA_ARGS=()

if [[ $# -gt 0 ]]; then
    case "$1" in
        --gui)
            MODE="gui"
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
        *)
            MODE="cli"
            EXTRA_ARGS=("$@")
            ;;
    esac
else
    # Default when double-clicked on Raspberry Pi OS Desktop without arguments
    if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
        MODE="gui"
    else
        MODE="cli"
    fi
fi

if [[ "$MODE" == "gui" ]]; then
    echo "Launching Peoplx Desktop GUI..."
    python3 "$PROJECT_DIR/src/gui.py"
elif [[ "$MODE" == "eval" ]]; then
    echo "Running Peoplx Accuracy Evaluation..."
    python3 "$PROJECT_DIR/src/evaluate.py" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    if [[ -t 0 ]]; then
        read -r -p "Press Enter to close..." _
    fi
else
    echo "Running Peoplx Crowd Estimation Pipeline (Pi 3B+ Default: imgsz=320, conf=0.25)..."
    python3 "$PROJECT_DIR/src/main.py" --imgsz 320 --conf 0.25 --backend auto "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    if [[ -t 0 ]]; then
        echo ""
        read -r -p "Processing finished. Press Enter to close..." _
    fi
fi
