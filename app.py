"""
app.py
------
Single integrated entry point for the Peoplx Crowd Estimation System:
1. Local Flask web dashboard (accessible over LAN / mobile hotspot)
2. Single-worker YOLOv8n + OpenCV detection service (1 GB RAM safe)
3. Synchronized Raspberry Pi GPIO hardware controller (NEXT/PREV buttons, LEDs, Display)
4. Lightweight SQLite processing history
"""

import argparse
import atexit
import signal
import socket
import sys
from pathlib import Path
from typing import Any, Optional
from flask import Flask

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from hardware.hardware_manager import HardwareManager
from web.api import api_bp
from web.routes import pages_bp
from web.services.detection_service import DetectionService
from web.services.history_service import HistoryService
from web.services.image_service import ImageService
from web.services.state_manager import AppStateManager
from web.services.system_service import SystemService


def create_app(
    detector: Optional[Any] = None,
    gpio_config: Optional[config.GPIOConfig] = None,
    hardware_mode: Optional[str] = None,
    preload_model: Optional[bool] = None,
    samples_dir: Path = config.SAMPLES_DIR,
    uploads_dir: Path = config.UPLOADS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    history_db_path: Path = config.HISTORY_DB_PATH,
    imgsz: int = config.DEFAULT_IMAGE_SIZE,
    conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
    backend: str = config.DEFAULT_BACKEND,
) -> Flask:
    """
    Create and configure the integrated Flask + Hardware + Detection application.
    Allows clean dependency injection (e.g., mocked detector and simulation GPIO)
    during automated unit testing without requiring physical hardware.
    """
    config.ensure_runtime_directories()

    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "web" / "templates"),
        static_folder=str(PROJECT_ROOT / "web" / "static"),
    )
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES

    image_service = ImageService(
        samples_dir=samples_dir,
        uploads_dir=uploads_dir,
        processed_dir=processed_dir,
    )
    history_service = HistoryService(db_path=history_db_path)
    system_service = SystemService(storage_root=PROJECT_ROOT)

    samples = image_service.list_samples()
    state_manager = AppStateManager(samples=samples)

    hardware_manager = HardwareManager(
        state_manager=state_manager,
        gpio_config=gpio_config or config.DEFAULT_GPIO_CONFIG,
        hardware_mode=hardware_mode or config.HARDWARE_MODE,
    )

    should_preload = config.PRELOAD_MODEL_AT_STARTUP if preload_model is None else preload_model
    detection_service = DetectionService(
        state_manager=state_manager,
        image_service=image_service,
        history_service=history_service,
        detector=detector,
        model_name=config.DEFAULT_MODEL_NAME,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        backend=backend,
        preload=should_preload,
    )

    app.extensions["peoplx"] = {
        "state_manager": state_manager,
        "image_service": image_service,
        "history_service": history_service,
        "system_service": system_service,
        "hardware_manager": hardware_manager,
        "detection_service": detection_service,
    }

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)

    def shutdown_resources() -> None:
        state_manager.set_shutdown()
        detection_service.shutdown()
        hardware_manager.shutdown()

    app.extensions["peoplx"]["shutdown"] = shutdown_resources
    return app


def _get_local_ip() -> str:
    """Best-effort detection of LAN/hotspot IP address for terminal banner."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Peoplx Integrated Flask + GPIO Server")
    parser.add_argument("--host", type=str, default=config.FLASK_HOST, help="Bind host (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=config.FLASK_PORT, help="Bind port (default 5000)")
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMAGE_SIZE, help="YOLO input size (default 320)")
    parser.add_argument("--conf", type=float, default=config.DEFAULT_CONF_THRESHOLD, help="Confidence threshold")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "pytorch", "onnx_dnn", "ncnn"],
        default=config.DEFAULT_BACKEND,
        help="Detection inference backend",
    )
    parser.add_argument(
        "--hardware",
        type=str,
        choices=["simulation", "gpio"],
        default=config.HARDWARE_MODE,
        help="Hardware controller mode ('simulation' until BCM pins are confirmed)",
    )
    parser.add_argument("--no-preload", action="store_true", help="Defer model loading until first inference")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_arguments()
    app = create_app(
        hardware_mode=args.hardware,
        preload_model=not args.no_preload,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        backend=args.backend,
    )

    shutdown_fn = app.extensions["peoplx"]["shutdown"]
    cleaned_up = {"done": False}

    def graceful_exit(*_args) -> None:
        if not cleaned_up["done"]:
            cleaned_up["done"] = True
            print("\n[Peoplx] Shutting down detection worker and resetting GPIO LEDs/Display...")
            shutdown_fn()

    atexit.register(graceful_exit)
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda s, f: (graceful_exit(), sys.exit(0)))
            except Exception:
                pass

    lan_ip = _get_local_ip()
    hw_status = app.extensions["peoplx"]["hardware_manager"].get_status()
    print("=" * 68)
    print("        PEOPLX INTEGRATED CROWD ESTIMATION SERVER")
    print("=" * 68)
    print(f"Local URL        : http://127.0.0.1:{args.port}")
    print(f"Network/Hotspot  : http://{lan_ip}:{args.port}")
    print(f"Hardware Mode    : {hw_status['mode'].upper()} (Confirmed: {hw_status['pin_mapping_confirmed']})")
    if hw_status.get("warning"):
        print(f"Hardware Notice  : {hw_status['warning']}")
    print(f"Inference Config : backend={args.backend} | imgsz={args.imgsz} | conf={args.conf}")
    print("=" * 68)

    try:
        app.run(
            host=args.host,
            port=args.port,
            debug=False,
            threaded=True,
            use_reloader=False,  # Prevent duplicate GPIO initialization processes!
        )
    finally:
        graceful_exit()


if __name__ == "__main__":
    main()
