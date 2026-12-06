"""
state_manager.py
----------------
Thread-safe single source of truth synchronizing:
- Web dashboard state
- Physical NEXT / PREV push buttons
- Green / Red status LEDs
- Physical display output
- Current uploaded/selected sample image & latest detection result
"""

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional


class AppStateManager:
    """Centralized, thread-safe application state shared by Flask and HardwareManager."""

    def __init__(self, samples: Optional[List[Dict[str, str]]] = None) -> None:
        self._lock = threading.RLock()
        self._observers: List[Callable[[dict], None]] = []

        self._system_status: str = "ONLINE"
        self._is_processing: bool = False
        self._samples: List[Dict[str, str]] = list(samples or [])
        self._selected_sample_index: int = 0

        self._current_image_name: Optional[str] = None
        self._current_source: Optional[str] = None
        self._current_upload_filename: Optional[str] = None
        self._original_preview_url: Optional[str] = None
        self._annotated_preview_url: Optional[str] = None

        self._latest_count: Optional[int] = None
        self._latest_processing_time: Optional[float] = None
        self._latest_conf: Optional[float] = None
        self._latest_imgsz: Optional[int] = None
        self._latest_model: Optional[str] = None
        self._latest_backend: Optional[str] = None
        self._latest_timestamp: Optional[str] = None
        self._error_message: Optional[str] = None

        self._version: int = 1

    def subscribe(self, callback: Callable[[dict], None]) -> None:
        """Register an observer callback notified whenever state changes."""
        with self._lock:
            if callback not in self._observers:
                self._observers.append(callback)

    def _notify(self) -> None:
        snapshot = self.get_snapshot()
        with self._lock:
            observers = list(self._observers)
        for cb in observers:
            try:
                cb(snapshot)
            except Exception:
                # Never allow an observer failure to break state synchronization
                pass

    def set_samples(self, samples: List[Dict[str, str]]) -> None:
        with self._lock:
            self._samples = list(samples)
            if self._samples:
                self._selected_sample_index %= len(self._samples)
            else:
                self._selected_sample_index = 0
            self._version += 1
        self._notify()

    def next_sample(self) -> Optional[Dict[str, str]]:
        """Advance sample selection clockwise; does NOT launch processing automatically."""
        with self._lock:
            if not self._samples:
                return None
            self._selected_sample_index = (self._selected_sample_index + 1) % len(self._samples)
            selected = dict(self._samples[self._selected_sample_index])
            self._version += 1
        self._notify()
        return selected

    def prev_sample(self) -> Optional[Dict[str, str]]:
        """Move sample selection counter-clockwise; does NOT launch processing automatically."""
        with self._lock:
            if not self._samples:
                return None
            self._selected_sample_index = (self._selected_sample_index - 1) % len(self._samples)
            selected = dict(self._samples[self._selected_sample_index])
            self._version += 1
        self._notify()
        return selected

    def select_sample(self, index: int) -> Optional[Dict[str, str]]:
        with self._lock:
            if not self._samples or index < 0 or index >= len(self._samples):
                return None
            self._selected_sample_index = index
            selected = dict(self._samples[self._selected_sample_index])
            self._version += 1
        self._notify()
        return selected

    def get_selected_sample(self) -> Optional[Dict[str, str]]:
        with self._lock:
            if not self._samples:
                return None
            return dict(self._samples[self._selected_sample_index])

    def set_uploaded_image(self, saved_filename: str, preview_url: str) -> None:
        with self._lock:
            self._current_upload_filename = saved_filename
            self._current_image_name = saved_filename
            self._current_source = "upload"
            self._original_preview_url = preview_url
            self._annotated_preview_url = None
            self._error_message = None
            self._version += 1
        self._notify()

    def clear_uploaded_image(self) -> None:
        with self._lock:
            self._current_upload_filename = None
            if self._current_source == "upload":
                self._current_image_name = None
                self._current_source = None
                self._original_preview_url = None
                self._annotated_preview_url = None
            self._error_message = None
            if not self._is_processing:
                self._system_status = "ONLINE"
            self._version += 1
        self._notify()

    def try_start_processing(self, image_name: str, source: str, original_url: str) -> bool:
        """
        Atomically acquire the single processing slot.
        Returns False if an inference job is already active (prevents 1 GB RAM exhaustion).
        """
        with self._lock:
            if self._is_processing:
                return False
            self._is_processing = True
            self._system_status = "PROCESSING"
            self._current_image_name = image_name
            self._current_source = source
            self._original_preview_url = original_url
            self._error_message = None
            self._version += 1
        self._notify()
        return True

    def complete_processing_success(
        self,
        image_name: str,
        source: str,
        original_url: str,
        annotated_url: str,
        count: int,
        processing_time: float,
        conf: float,
        imgsz: int,
        model_name: str,
        backend_used: str,
    ) -> None:
        with self._lock:
            self._is_processing = False
            self._system_status = "ONLINE"
            self._current_image_name = image_name
            self._current_source = source
            self._original_preview_url = original_url
            self._annotated_preview_url = annotated_url
            self._latest_count = int(count)
            self._latest_processing_time = round(float(processing_time), 3)
            self._latest_conf = float(conf)
            self._latest_imgsz = int(imgsz)
            self._latest_model = str(model_name)
            self._latest_backend = str(backend_used)
            self._latest_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            self._error_message = None
            self._version += 1
        self._notify()

    def complete_processing_error(self, message: str) -> None:
        with self._lock:
            self._is_processing = False
            self._system_status = "ERROR"
            self._error_message = str(message)
            self._latest_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            self._version += 1
        self._notify()

    def set_shutdown(self) -> None:
        with self._lock:
            self._is_processing = False
            self._system_status = "SHUTDOWN"
            self._version += 1
        self._notify()

    def get_snapshot(self) -> dict:
        with self._lock:
            selected_sample = (
                dict(self._samples[self._selected_sample_index])
                if self._samples
                else None
            )
            return {
                "version": self._version,
                "system_status": self._system_status,
                "is_processing": self._is_processing,
                "samples": list(self._samples),
                "total_samples": len(self._samples),
                "selected_sample_index": self._selected_sample_index,
                "selected_sample": selected_sample,
                "current_image_name": self._current_image_name,
                "current_source": self._current_source,
                "current_upload_filename": self._current_upload_filename,
                "original_preview_url": self._original_preview_url,
                "annotated_preview_url": self._annotated_preview_url,
                "latest_count": self._latest_count,
                "latest_processing_time": self._latest_processing_time,
                "latest_conf": self._latest_conf,
                "latest_imgsz": self._latest_imgsz,
                "latest_model": self._latest_model,
                "latest_backend": self._latest_backend,
                "latest_timestamp": self._latest_timestamp,
                "error_message": self._error_message,
            }
