"""
api.py
------
Lightweight JSON REST endpoints for dashboard updates, image upload,
single-worker processing, sample navigation, SQLite history, and hardware sync.
"""

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request
import config
from web.services.image_service import ImageValidationError

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _ctx() -> dict:
    return current_app.extensions["peoplx"]


@api_bp.route("/status", methods=["GET"])
def get_status():
    ctx = _ctx()
    return jsonify({
        "state": ctx["state_manager"].get_snapshot(),
        "hardware": ctx["hardware_manager"].get_status(),
        "system": ctx["system_service"].get_metrics(),
        "model": ctx["detection_service"].get_model_info(),
    })


@api_bp.route("/upload", methods=["POST"])
def upload_image():
    ctx = _ctx()
    img_svc = ctx["image_service"]
    state_mgr = ctx["state_manager"]

    if "file" not in request.files:
        return jsonify({"error": "No 'file' field provided in upload request."}), 400

    file_storage = request.files["file"]
    try:
        saved = img_svc.save_uploaded_file(file_storage)
    except ImageValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed saving upload: {exc}"}), 500

    state_mgr.set_uploaded_image(saved["filename"], saved["url"])
    return jsonify({"message": "Image uploaded successfully.", "file": saved}), 201


@api_bp.route("/upload/clear", methods=["POST"])
def clear_upload():
    ctx = _ctx()
    ctx["state_manager"].clear_uploaded_image()
    return jsonify({"message": "Current upload selection cleared."})


@api_bp.route("/process", methods=["POST"])
def process_image():
    ctx = _ctx()
    state_mgr = ctx["state_manager"]
    img_svc = ctx["image_service"]
    det_svc = ctx["detection_service"]

    payload = request.get_json(silent=True) or {}
    source = str(payload.get("source", "")).strip().lower()
    snap = state_mgr.get_snapshot()

    if not source:
        source = "upload" if snap.get("current_upload_filename") else "sample"

    # Parse optional validated thresholds
    try:
        conf = float(payload.get("conf", det_svc.default_conf))
        conf = max(0.05, min(0.95, conf))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid confidence threshold."}), 400

    try:
        imgsz = int(payload.get("imgsz", det_svc.default_imgsz))
        if imgsz not in (160, 256, 320, 416, 480, 640):
            imgsz = det_svc.default_imgsz
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid image resolution."}), 400

    if source == "upload":
        fname = payload.get("filename") or snap.get("current_upload_filename")
        if not fname:
            return jsonify({"error": "No uploaded image selected to process."}), 400
        image_path = img_svc.resolve_safe_path(img_svc.uploads_dir, str(fname))
        if image_path is None or not image_path.is_file():
            return jsonify({"error": "Uploaded image file not found on storage."}), 404
        original_url = f"/media/uploads/{image_path.name}"
        image_name = image_path.name
    elif source == "sample":
        sample = state_mgr.get_selected_sample()
        if sample is None:
            return jsonify({"error": "No local sample images available in data/samples/."}), 404
        image_path = img_svc.resolve_safe_path(img_svc.samples_dir, sample["filename"])
        if image_path is None or not image_path.is_file():
            return jsonify({"error": "Selected sample image file is missing."}), 404
        original_url = sample["url"]
        image_name = sample["filename"]
    else:
        return jsonify({"error": f"Unknown source '{source}'. Expected 'upload' or 'sample'."}), 400

    accepted = det_svc.submit_job(
        image_path=image_path,
        image_name=image_name,
        source_type=source,
        original_url=original_url,
        conf_threshold=conf,
        imgsz=imgsz,
    )
    if not accepted:
        return jsonify({"error": "Another image is currently being processed. Please wait."}), 409

    return jsonify({
        "message": "Processing started.",
        "image_name": image_name,
        "source": source,
        "conf": conf,
        "imgsz": imgsz,
    }), 202


@api_bp.route("/samples", methods=["GET"])
def get_samples():
    snap = _ctx()["state_manager"].get_snapshot()
    return jsonify({
        "samples": snap["samples"],
        "selected_sample_index": snap["selected_sample_index"],
        "selected_sample": snap["selected_sample"],
        "total_samples": snap["total_samples"],
    })


@api_bp.route("/samples/next", methods=["POST"])
def next_sample():
    selected = _ctx()["state_manager"].next_sample()
    if selected is None:
        return jsonify({"error": "No sample images available."}), 404
    snap = _ctx()["state_manager"].get_snapshot()
    return jsonify({
        "selected_sample_index": snap["selected_sample_index"],
        "selected_sample": selected,
        "total_samples": snap["total_samples"],
    })


@api_bp.route("/samples/prev", methods=["POST"])
def prev_sample():
    selected = _ctx()["state_manager"].prev_sample()
    if selected is None:
        return jsonify({"error": "No sample images available."}), 404
    snap = _ctx()["state_manager"].get_snapshot()
    return jsonify({
        "selected_sample_index": snap["selected_sample_index"],
        "selected_sample": selected,
        "total_samples": snap["total_samples"],
    })


@api_bp.route("/samples/select", methods=["POST"])
def select_sample():
    payload = request.get_json(silent=True) or {}
    try:
        index = int(payload.get("index", -1))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid sample index."}), 400

    selected = _ctx()["state_manager"].select_sample(index)
    if selected is None:
        return jsonify({"error": "Sample index out of range."}), 404
    snap = _ctx()["state_manager"].get_snapshot()
    return jsonify({
        "selected_sample_index": snap["selected_sample_index"],
        "selected_sample": selected,
        "total_samples": snap["total_samples"],
    })


@api_bp.route("/history", methods=["GET"])
def get_history():
    try:
        limit = min(config.MAX_HISTORY_RECORDS, max(1, int(request.args.get("limit", 50))))
    except (ValueError, TypeError):
        limit = 50
    records = _ctx()["history_service"].list_records(limit=limit)
    return jsonify({"records": records})


@api_bp.route("/history/clear", methods=["POST"])
def clear_history():
    ctx = _ctx()
    payload = request.get_json(silent=True) or {}
    delete_files = bool(payload.get("delete_files", False))

    deleted_rows = ctx["history_service"].clear_history()
    removed_files = ctx["image_service"].clear_stored_files() if delete_files else 0
    if delete_files:
        ctx["state_manager"].clear_uploaded_image()

    return jsonify({
        "message": "History cleared.",
        "deleted_rows": deleted_rows,
        "removed_files": removed_files,
    })


@api_bp.route("/hardware/status", methods=["GET"])
def hardware_status():
    return jsonify(_ctx()["hardware_manager"].get_status())


@api_bp.route("/hardware/simulate-button", methods=["POST"])
def simulate_hardware_button():
    """Allow dashboard hardware diagnostics to trigger ButtonController events cleanly."""
    payload = request.get_json(silent=True) or {}
    btn = str(payload.get("button", "")).lower().strip()
    hw = _ctx()["hardware_manager"]

    if btn == "next":
        accepted = hw.buttons.trigger_next()
    elif btn == "prev":
        accepted = hw.buttons.trigger_prev()
    else:
        return jsonify({"error": "Specify button as 'next' or 'prev'."}), 400

    snap = _ctx()["state_manager"].get_snapshot()
    return jsonify({
        "accepted": accepted,
        "selected_sample_index": snap["selected_sample_index"],
        "selected_sample": snap["selected_sample"],
        "hardware": hw.get_status(),
    })
