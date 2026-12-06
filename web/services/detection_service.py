"""
detection_service.py
------------------
Single-worker background YOLO detection service for the Flask dashboard.
Ensures at most ONE inference job executes at a time (essential for 1 GB RAM)
and preserves the existing YOLOv8n + OpenCV pipeline (`PersonDetector`, `draw_detections`).
"""

import gc
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional
import cv2
import config
from src.detector import PersonDetector
from src.image_processor import draw_detections, load_image
from web.services.history_service import HistoryService
from web.services.image_service import ImageService
from web.services.state_manager import AppStateManager


class DetectionService:
    """
    Serializes crowd estimation jobs through a single background worker thread.
    Loads one detector instance once and reuses it across all requests.
    """

    def __init__(
        self,
        state_manager: AppStateManager,
        image_service: ImageService,
        history_service: HistoryService,
        detector: Optional[Any] = None,
        model_name: str = config.DEFAULT_MODEL_NAME,
        conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
        imgsz: int = config.DEFAULT_IMAGE_SIZE,
        backend: str = config.DEFAULT_BACKEND,
        preload: bool = False,
    ) -> None:
        self.state_manager = state_manager
        self.image_service = image_service
        self.history_service = history_service

        self.model_name = model_name
        self.default_conf = float(conf_threshold)
        self.default_imgsz = int(imgsz)
        self.default_backend = str(backend)

        self._detector: Optional[Any] = detector
        self._detector_lock = threading.Lock()
        self._job_queue: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="PeoplxDetectionWorker", daemon=True)
        self._worker.start()

        if preload and self._detector is None:
            try:
                self._get_detector()
            except Exception as exc:
                print(f"[DetectionService] Deferred startup model preload failed: {exc}")

    def _resolve_model_target(self) -> str:
        """Select .onnx, _ncnn_model/, or .pt inside models/ consistently."""
        local_pt = config.MODELS_DIR / self.model_name
        local_onnx = config.MODELS_DIR / config.DEFAULT_ONNX_NAME
        local_ncnn = config.MODELS_DIR / f"{Path(self.model_name).stem}_ncnn_model"

        if self.default_backend == "onnx_dnn" and local_onnx.is_file():
            return str(local_onnx)
        if self.default_backend == "ncnn" and local_ncnn.is_dir():
            return str(local_ncnn)

        # In auto mode, check NCNN if package exists, else .pt if PyTorch exists, else .onnx
        if self.default_backend == "auto":
            if (local_ncnn / "model.ncnn.param").is_file():
                try:
                    import ncnn  # noqa: F401
                    return str(local_ncnn)
                except ImportError:
                    pass
            if local_pt.is_file():
                return str(local_pt)
            if local_onnx.is_file():
                return str(local_onnx)

        return str(local_pt) if local_pt.exists() else self.model_name

    def _get_detector(self) -> Any:
        with self._detector_lock:
            if self._detector is None:
                target = self._resolve_model_target()
                self._detector = PersonDetector(
                    model_name_or_path=target,
                    conf_threshold=self.default_conf,
                    device=config.INFERENCE_DEVICE,
                    imgsz=self.default_imgsz,
                    backend=self.default_backend,
                )
            return self._detector

    def get_model_info(self) -> dict:
        if self._detector is not None:
            return {
                "loaded": True,
                "model": self.model_name,
                "backend": getattr(self._detector, "active_backend", self.default_backend),
                "imgsz": self.default_imgsz,
                "conf": self.default_conf,
                "device": config.INFERENCE_DEVICE,
            }
        return {
            "loaded": False,
            "model": self.model_name,
            "backend": self.default_backend,
            "imgsz": self.default_imgsz,
            "conf": self.default_conf,
            "device": config.INFERENCE_DEVICE,
        }

    def submit_job(
        self,
        image_path: Path,
        image_name: str,
        source_type: str,
        original_url: str,
        conf_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> bool:
        """
        Submit an image for sequential processing.
        Returns False immediately if another job is currently running.
        """
        if not self.state_manager.try_start_processing(image_name, source_type, original_url):
            return False

        job = {
            "image_path": Path(image_path),
            "image_name": image_name,
            "source_type": source_type,
            "original_url": original_url,
            "conf": float(conf_threshold) if conf_threshold is not None else self.default_conf,
            "imgsz": int(imgsz) if imgsz is not None else self.default_imgsz,
        }
        try:
            self._job_queue.put_nowait(job)
            return True
        except queue.Full:
            self.state_manager.complete_processing_error("Processing queue is busy.")
            return False

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._job_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                self._job_queue.task_done()
                break

            try:
                self._execute_job(job)
            finally:
                self._job_queue.task_done()

    def _execute_job(self, job: dict) -> None:
        image_path: Path = job["image_path"]
        image_name: str = job["image_name"]
        source_type: str = job["source_type"]
        original_url: str = job["original_url"]
        conf: float = job["conf"]
        imgsz: int = job["imgsz"]

        t_start = time.perf_counter()
        raw_img = None
        annotated_img = None

        try:
            raw_img = load_image(image_path)
            if raw_img is None:
                raise ValueError(f"Could not read image '{image_name}'. File may be corrupted or missing.")

            detector = self._get_detector()
            result = detector.detect(raw_img, conf_threshold=conf, imgsz=imgsz)

            annotated_img = draw_detections(raw_img, result.detections, result.count)
            # Immediately release raw input pixels before encoding output image
            del raw_img
            raw_img = None

            out_name = f"proc_{uuid.uuid4().hex[:8]}_{Path(image_name).stem}.jpg"
            out_path = self.image_service.resolve_safe_path(self.image_service.processed_dir, out_name)
            if out_path is None:
                raise RuntimeError("Invalid processed output path.")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            saved = bool(cv2.imwrite(str(out_path), annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 90]))
            if not saved:
                raise RuntimeError("Failed writing annotated output image to microSD storage.")

            del annotated_img
            annotated_img = None
            gc.collect()

            elapsed = time.perf_counter() - t_start
            annotated_url = f"/media/processed/{out_name}"
            backend_used = getattr(detector, "active_backend", self.default_backend)

            self.history_service.add_record(
                image_name=image_name,
                source_type=source_type,
                estimated_count=result.count,
                processing_time_seconds=elapsed,
                conf_threshold=conf,
                imgsz=imgsz,
                model_name=self.model_name,
                backend_used=backend_used,
                status="SUCCESS",
                original_url=original_url,
                annotated_url=annotated_url,
            )

            self.state_manager.complete_processing_success(
                image_name=image_name,
                source=source_type,
                original_url=original_url,
                annotated_url=annotated_url,
                count=result.count,
                processing_time=elapsed,
                conf=conf,
                imgsz=imgsz,
                model_name=self.model_name,
                backend_used=backend_used,
            )

        except Exception as exc:
            elapsed = time.perf_counter() - t_start
            err_msg = str(exc)

            self.history_service.add_record(
                image_name=image_name,
                source_type=source_type,
                estimated_count=0,
                processing_time_seconds=elapsed,
                conf_threshold=conf,
                imgsz=imgsz,
                model_name=self.model_name,
                backend_used=self.default_backend,
                status="ERROR",
                original_url=original_url,
                annotated_url=None,
                error_message=err_msg,
            )
            self.state_manager.complete_processing_error(err_msg)
        finally:
            if raw_img is not None:
                del raw_img
            if annotated_img is not None:
                del annotated_img
            gc.collect()

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self._job_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
