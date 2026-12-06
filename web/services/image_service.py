"""
image_service.py
----------------
Handles secure upload validation, path traversal prevention, local sample
discovery, processed image persistence, and explicit storage cleanup.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import config


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security, extension, size, or decoding checks."""


class ImageService:
    """Manages local samples, uploads, and annotated processed images."""

    def __init__(
        self,
        samples_dir: Path = config.SAMPLES_DIR,
        uploads_dir: Path = config.UPLOADS_DIR,
        processed_dir: Path = config.PROCESSED_DIR,
        max_upload_bytes: int = config.MAX_UPLOAD_BYTES,
    ) -> None:
        self.samples_dir = Path(samples_dir)
        self.uploads_dir = Path(uploads_dir)
        self.processed_dir = Path(processed_dir)
        self.max_upload_bytes = int(max_upload_bytes)

        for d in (self.samples_dir, self.uploads_dir, self.processed_dir):
            d.mkdir(parents=True, exist_ok=True)

    def list_samples(self) -> List[Dict[str, str]]:
        """Discover local sample image filenames (without pre-loading pixels into RAM)."""
        if not self.samples_dir.is_dir():
            return []

        items: List[Dict[str, str]] = []
        for idx, file_path in enumerate(sorted(self.samples_dir.iterdir())):
            if file_path.is_file() and file_path.suffix.lower() in config.ALLOWED_EXTENSIONS:
                items.append({
                    "index": idx,
                    "filename": file_path.name,
                    "display_name": file_path.stem.replace("_", " ").title(),
                    "url": f"/media/samples/{file_path.name}",
                })
        return items

    def resolve_safe_path(self, base_dir: Path, filename: str) -> Optional[Path]:
        """Prevent path traversal and confirm the target resides strictly inside `base_dir`."""
        clean_name = Path(filename).name
        if not clean_name or clean_name != filename or clean_name in {".", ".."}:
            return None
        candidate = (base_dir / clean_name).resolve()
        try:
            candidate.relative_to(base_dir.resolve())
        except ValueError:
            return None
        return candidate

    def save_uploaded_file(self, file_storage) -> Dict[str, str]:
        """
        Validate and save an uploaded Flask FileStorage image safely to `uploads_dir`.
        Rejects unsupported extensions, empty payloads, oversized files, path traversal
        attempts, and corrupted/non-image payloads masquerading as images.
        """
        if file_storage is None or not getattr(file_storage, "filename", ""):
            raise ImageValidationError("No image file selected.")

        raw_name = str(file_storage.filename)
        safe_name = secure_filename(Path(raw_name).name)
        if not safe_name:
            raise ImageValidationError("Invalid filename.")

        ext = Path(safe_name).suffix.lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported file format '{ext or 'none'}'. Allowed formats: JPG, JPEG, PNG."
            )

        data = file_storage.read(self.max_upload_bytes + 1)
        if not data:
            raise ImageValidationError("Uploaded file is empty.")

        if len(data) > self.max_upload_bytes:
            raise ImageValidationError(
                f"File exceeds maximum allowed size of {self.max_upload_bytes // (1024 * 1024)} MB."
            )

        # Decode image bytes in memory once to guarantee genuine image payload
        arr = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None or decoded.size == 0:
            raise ImageValidationError("Uploaded file is corrupted or not a valid image.")
        img_h, img_w = decoded.shape[:2]
        del decoded
        del arr

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        stored_name = f"{timestamp}_{short_id}_{safe_name}"
        dest_path = self.resolve_safe_path(self.uploads_dir, stored_name)
        if dest_path is None:
            raise ImageValidationError("Unsafe destination path.")

        dest_path.write_bytes(data)

        return {
            "filename": stored_name,
            "original_name": safe_name,
            "width": img_w,
            "height": img_h,
            "size_bytes": len(data),
            "url": f"/media/uploads/{stored_name}",
        }

    def clear_stored_files(self) -> int:
        """Delete user uploads and processed files ONLY when explicitly requested."""
        removed = 0
        for folder in (self.uploads_dir, self.processed_dir):
            if not folder.is_dir():
                continue
            for item in folder.iterdir():
                if item.is_file() and item.suffix.lower() in config.ALLOWED_EXTENSIONS:
                    try:
                        item.unlink()
                        removed += 1
                    except OSError:
                        pass
        return removed
