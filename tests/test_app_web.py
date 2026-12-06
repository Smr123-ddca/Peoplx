"""
test_app_web.py
---------------
Automated tests for the integrated Peoplx Flask web dashboard, API routes,
secure upload validation, single-worker processing, sample navigation,
SQLite history, and error recovery (using mocked detector and simulated GPIO).
"""

import io
import time
from pathlib import Path
import cv2
import numpy as np
import pytest

from app import create_app
from src.detector import DetectionResult


class MockDetector:
    """Fast deterministic mock replacing YOLO inference during web tests."""

    active_backend = "mock_cpu"

    def __init__(self, count: int = 5, delay: float = 0.0, raise_error: bool = False):
        self.count = count
        self.delay = delay
        self.raise_error = raise_error

    def detect(self, image, conf_threshold=0.25, imgsz=320):
        if self.delay > 0:
            time.sleep(self.delay)
        if self.raise_error:
            raise RuntimeError("Simulated inference failure")
        detections = [
            {
                "bbox": [10 + i * 20, 20, 25 + i * 20, 80],
                "confidence": 0.90,
                "class_id": 0,
                "class_name": "person",
            }
            for i in range(self.count)
        ]
        return DetectionResult(detections=detections, count=len(detections), inference_time=0.012)


def _make_jpeg_bytes(width: int = 160, height: int = 120) -> bytes:
    img = np.full((height, width, 3), 100, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def web_env(tmp_path):
    samples_dir = tmp_path / "samples"
    uploads_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    history_db = tmp_path / "history" / "test_history.db"
    samples_dir.mkdir(parents=True)

    # Create 3 synthetic local sample images
    for idx in range(3):
        sample_path = samples_dir / f"sample_0{idx + 1}.jpg"
        sample_path.write_bytes(_make_jpeg_bytes())

    mock_det = MockDetector(count=4)
    app = create_app(
        detector=mock_det,
        hardware_mode="simulation",
        preload_model=False,
        samples_dir=samples_dir,
        uploads_dir=uploads_dir,
        processed_dir=processed_dir,
        history_db_path=history_db,
    )
    app.config["TESTING"] = True
    yield app, mock_det, uploads_dir, processed_dir
    app.extensions["peoplx"]["shutdown"]()


def test_dashboard_routes_load(web_env):
    app, _, _, _ = web_env
    client = app.test_client()

    for route in ("/", "/processing", "/samples", "/history", "/hardware"):
        resp = client.get(route)
        assert resp.status_code == 200
        assert b"PEOPLX" in resp.data

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    data = status_resp.get_json()
    assert data["state"]["system_status"] == "ONLINE"
    assert data["state"]["total_samples"] == 3


def test_upload_validation_and_rejection(web_env):
    app, _, uploads_dir, _ = web_env
    client = app.test_client()

    # 1. Reject missing file
    assert client.post("/api/upload").status_code == 400

    # 2. Reject unsupported extension (.txt / script)
    r_bad_ext = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"print('hi')"), "script.py")},
        content_type="multipart/form-data",
    )
    assert r_bad_ext.status_code == 400
    assert "Unsupported file format" in r_bad_ext.get_json()["error"]

    # 3. Reject empty file
    r_empty = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b""), "empty.jpg")},
        content_type="multipart/form-data",
    )
    assert r_empty.status_code == 400

    # 4. Reject corrupted/fake bytes disguised with .jpg extension
    r_fake = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"MZ_FAKE_EXECUTABLE_BYTES"), "malware.jpg")},
        content_type="multipart/form-data",
    )
    assert r_fake.status_code == 400
    assert "corrupted or not a valid image" in r_fake.get_json()["error"]

    # 5. Accept valid JPEG even with unsafe path traversal name -> sanitized safely inside uploads_dir
    r_ok = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "../../crowd photo.jpg")},
        content_type="multipart/form-data",
    )
    assert r_ok.status_code == 201
    saved = r_ok.get_json()["file"]
    assert ".." not in saved["filename"]
    assert (uploads_dir / saved["filename"]).is_file()

    # 6. Media endpoint blocks path traversal
    assert client.get("/media/uploads/../test_history.db").status_code == 404


def test_upload_and_process_workflow_and_history(web_env):
    app, _, _, processed_dir = web_env
    client = app.test_client()

    r_up = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(_make_jpeg_bytes()), "test_crowd.jpg")},
        content_type="multipart/form-data",
    )
    assert r_up.status_code == 201

    r_proc = client.post(
        "/api/process",
        json={"source": "upload", "conf": 0.25, "imgsz": 320},
    )
    assert r_proc.status_code == 202

    # Wait briefly for single background worker to finish
    for _ in range(30):
        st = client.get("/api/status").get_json()
        if not st["state"]["is_processing"] and st["state"]["annotated_preview_url"]:
            break
        time.sleep(0.05)

    st = client.get("/api/status").get_json()
    assert st["state"]["latest_count"] == 4
    assert st["state"]["system_status"] == "ONLINE"
    assert st["hardware"]["leds"]["state"] == "SUCCESS"
    assert st["hardware"]["leds"]["green_on"] is True
    assert st["hardware"]["leds"]["red_on"] is False

    # Verify annotated file exists on disk
    ann_name = Path(st["state"]["annotated_preview_url"]).name
    assert (processed_dir / ann_name).is_file()

    # Verify SQLite history recorded
    hist = client.get("/api/history").get_json()["records"]
    assert len(hist) == 1
    assert hist[0]["estimated_count"] == 4
    assert hist[0]["status"] == "SUCCESS"

    # Explicit clear history
    r_clr = client.post("/api/history/clear", json={"delete_files": True})
    assert r_clr.status_code == 200
    assert len(client.get("/api/history").get_json()["records"]) == 0


def test_concurrent_processing_prevented_and_error_sets_red_led(tmp_path):
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True)
    (samples_dir / "sample_01.jpg").write_bytes(_make_jpeg_bytes())

    slow_det = MockDetector(count=2, delay=0.25)
    app = create_app(
        detector=slow_det,
        hardware_mode="simulation",
        preload_model=False,
        samples_dir=samples_dir,
        uploads_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        history_db_path=tmp_path / "history" / "h.db",
    )
    app.config["TESTING"] = True
    client = app.test_client()

    try:
        r1 = client.post("/api/process", json={"source": "sample"})
        assert r1.status_code == 202

        # Second concurrent request while busy must be rejected (409 Conflict)
        r2 = client.post("/api/process", json={"source": "sample"})
        assert r2.status_code == 409

        # Wait for first job to finish
        for _ in range(40):
            if not client.get("/api/status").get_json()["state"]["is_processing"]:
                break
            time.sleep(0.05)

        # Simulate inference error -> system ERROR + Red LED ON
        slow_det.delay = 0.0
        slow_det.raise_error = True
        r3 = client.post("/api/process", json={"source": "sample"})
        assert r3.status_code == 202

        for _ in range(30):
            st = client.get("/api/status").get_json()
            if not st["state"]["is_processing"] and st["state"]["system_status"] == "ERROR":
                break
            time.sleep(0.05)

        st = client.get("/api/status").get_json()
        assert st["state"]["system_status"] == "ERROR"
        assert st["hardware"]["leds"]["state"] == "ERROR"
        assert st["hardware"]["leds"]["green_on"] is False
        assert st["hardware"]["leds"]["red_on"] is True
    finally:
        app.extensions["peoplx"]["shutdown"]()
