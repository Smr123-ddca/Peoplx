"""
config.py
---------
Centralized configuration for the Peoplx Crowd Estimation system
(Flask Web Dashboard + YOLOv8n/OpenCV Pipeline + Raspberry Pi GPIO Hardware).

Pin mapping confirmed directly against the supplied Raspberry Pi 3 Model B+
circuit diagram:
- OLED (0.96" I2C SSD1306): VCC -> Pin 1 (3.3V), GND -> Pin 6 (GND),
                            SDA -> BCM GPIO 2 (Pin 3), SCL -> BCM GPIO 3 (Pin 5)
- NEXT Push Button        : BCM GPIO 17 (Pin 11) -> active-LOW to GND
- PREV Push Button        : BCM GPIO 27 (Pin 13) -> active-LOW to GND
- Green Status LED        : BCM GPIO 22 (Pin 15) -> series resistor -> GND
- Red Status LED          : BCM GPIO 23 (Pin 16) -> series resistor -> GND
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any

# ==============================================================================
# 1. DIRECTORY & STORAGE PATHS
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATASET_DIR: Path = PROJECT_ROOT / "dataset"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLES_DIR: Path = DATA_DIR / "samples"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
PROCESSED_DIR: Path = DATA_DIR / "processed"
HISTORY_DIR: Path = DATA_DIR / "history"
HISTORY_DB_PATH: Path = HISTORY_DIR / "peoplx_history.db"

# ==============================================================================
# 2. MODEL & INFERENCE SETTINGS (Raspberry Pi 3B+ 1 GB RAM Optimized)
# ==============================================================================
DEFAULT_MODEL_NAME: str = os.environ.get("PEOPLX_MODEL", "yolov8n.pt")
DEFAULT_ONNX_NAME: str = os.environ.get("PEOPLX_ONNX_MODEL", "yolov8n.onnx")
DEFAULT_IMAGE_SIZE: int = int(os.environ.get("PEOPLX_IMGSZ", "320"))
DEFAULT_CONF_THRESHOLD: float = float(os.environ.get("PEOPLX_CONF", "0.25"))
DEFAULT_BACKEND: str = os.environ.get("PEOPLX_BACKEND", "auto")
INFERENCE_DEVICE: str = "cpu"  # Strict CPU-only enforcement for Raspberry Pi 3B+
PRELOAD_MODEL_AT_STARTUP: bool = os.environ.get("PEOPLX_PRELOAD_MODEL", "1") == "1"

# ==============================================================================
# 3. WEB SERVER & UPLOAD VALIDATION SETTINGS
# ==============================================================================
FLASK_HOST: str = os.environ.get("PEOPLX_HOST", "0.0.0.0")
FLASK_PORT: int = int(os.environ.get("PEOPLX_PORT", "5000"))
FLASK_DEBUG: bool = os.environ.get("PEOPLX_DEBUG", "0") == "1"
SECRET_KEY: str = os.environ.get("PEOPLX_SECRET_KEY", "peoplx-local-lan-dev-key")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_SIZE_MB: int = 10
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MAX_HISTORY_RECORDS: int = 100

# ==============================================================================
# 4. CENTRALIZED GPIO PIN CONFIGURATION (BCM NUMBERING - CIRCUIT CONFIRMED)
# ==============================================================================
# Circuit diagram verified: set PEOPLX_GPIO_CONFIRMED=0 or PEOPLX_HARDWARE_MODE=simulation
# if running headless on a PC or without physical breadboard attached.
PIN_MAPPING_CONFIRMED: bool = os.environ.get("PEOPLX_GPIO_CONFIRMED", "1") == "1"
HARDWARE_MODE: str = os.environ.get(
    "PEOPLX_HARDWARE_MODE",
    "gpio" if PIN_MAPPING_CONFIRMED else "simulation",
)


@dataclass(frozen=True)
class GPIOConfig:
    """
    Centralized BCM pin assignments verified against the circuit schematic.
    All hardware controllers read pins exclusively from this configuration.
    """

    pin_numbering: str = "BCM"
    pin_mapping_confirmed: bool = PIN_MAPPING_CONFIRMED

    # Push buttons (Internal Pull-Up enabled; switch connects BCM pin to GND)
    next_button_pin: int = int(os.environ.get("PEOPLX_PIN_NEXT", "17"))
    prev_button_pin: int = int(os.environ.get("PEOPLX_PIN_PREV", "27"))
    button_pull_up: bool = True
    button_bounce_seconds: float = 0.20

    # Status LEDs (Current-limiting resistor in series to GND)
    green_led_pin: int = int(os.environ.get("PEOPLX_PIN_GREEN_LED", "22"))
    red_led_pin: int = int(os.environ.get("PEOPLX_PIN_RED_LED", "23"))

    # 0.96" I2C OLED Module (SSD1306 128x64, VCC=Pin 1 3V3, GND=Pin 6, SDA=BCM 2, SCL=BCM 3)
    display_interface: str = os.environ.get("PEOPLX_DISPLAY_INTERFACE", "i2c_oled_128x64")
    display_i2c_bus: int = int(os.environ.get("PEOPLX_I2C_BUS", "1"))
    display_i2c_address: int = int(os.environ.get("PEOPLX_I2C_ADDR", "0x3C"), 16)
    display_cols: int = int(os.environ.get("PEOPLX_DISPLAY_COLS", "21"))
    display_rows: int = int(os.environ.get("PEOPLX_DISPLAY_ROWS", "4"))

    def pin_table(self) -> list[Dict[str, Any]]:
        """Return structured pin table for diagnostics UI and documentation."""
        status_label = (
            "CONFIRMED (Circuit Verified)"
            if self.pin_mapping_confirmed
            else "SIMULATION / UNCONFIRMED"
        )
        return [
            {
                "component": "NEXT Push Button",
                "bcm_pin": self.next_button_pin,
                "physical_pin": 11 if self.next_button_pin == 17 else "Custom",
                "direction": "INPUT (Pull-Up)",
                "notes": "Connect switch between Pin 11 (BCM 17) and GND",
                "status": status_label,
            },
            {
                "component": "PREV Push Button",
                "bcm_pin": self.prev_button_pin,
                "physical_pin": 13 if self.prev_button_pin == 27 else "Custom",
                "direction": "INPUT (Pull-Up)",
                "notes": "Connect switch between Pin 13 (BCM 27) and GND",
                "status": status_label,
            },
            {
                "component": "Green Status LED (Success)",
                "bcm_pin": self.green_led_pin,
                "physical_pin": 15 if self.green_led_pin == 22 else "Custom",
                "direction": "OUTPUT",
                "notes": "Series resistor from Pin 15 (BCM 22) -> Green LED -> GND",
                "status": status_label,
            },
            {
                "component": "Red Status LED (Error)",
                "bcm_pin": self.red_led_pin,
                "physical_pin": 16 if self.red_led_pin == 23 else "Custom",
                "direction": "OUTPUT",
                "notes": "Series resistor from Pin 16 (BCM 23) -> Red LED -> GND",
                "status": status_label,
            },
            {
                "component": '0.96" I2C OLED (SSD1306 128x64)',
                "bcm_pin": "2 (SDA), 3 (SCL)",
                "physical_pin": "1 (3V3), 6 (GND), 3 (SDA), 5 (SCL)",
                "direction": f"I2C Bus {self.display_i2c_bus} @ {hex(self.display_i2c_address)}",
                "notes": "VCC=Pin 1 (3.3V), GND=Pin 6, SDA=Pin 3, SCL=Pin 5",
                "status": status_label,
            },
        ]


DEFAULT_GPIO_CONFIG = GPIOConfig()


def ensure_runtime_directories() -> None:
    """Create all local directories required by the integrated Flask & storage runtime."""
    for path in (
        DATA_DIR,
        SAMPLES_DIR,
        UPLOADS_DIR,
        PROCESSED_DIR,
        HISTORY_DIR,
        MODELS_DIR,
        OUTPUT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
