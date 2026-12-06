"""
routes.py
---------
Flask HTML page routes and secure local media file serving.
"""

from flask import Blueprint, abort, current_app, render_template, send_from_directory

pages_bp = Blueprint("pages", __name__)


def _common_context(active_page: str) -> dict:
    ctx = current_app.extensions["peoplx"]
    return {
        "active_page": active_page,
        "state": ctx["state_manager"].get_snapshot(),
        "hardware": ctx["hardware_manager"].get_status(),
        "system": ctx["system_service"].get_metrics(),
        "model": ctx["detection_service"].get_model_info(),
    }


@pages_bp.route("/")
def dashboard():
    return render_template("dashboard.html", **_common_context("dashboard"))


@pages_bp.route("/processing")
def processing():
    return render_template("processing.html", **_common_context("processing"))


@pages_bp.route("/samples")
def samples():
    return render_template("samples.html", **_common_context("samples"))


@pages_bp.route("/history")
def history():
    ctx = current_app.extensions["peoplx"]
    records = ctx["history_service"].list_records(limit=50)
    return render_template("history.html", records=records, **_common_context("history"))


@pages_bp.route("/hardware")
def hardware():
    return render_template("hardware.html", **_common_context("hardware"))


@pages_bp.route("/media/<category>/<path:filename>")
def serve_media(category: str, filename: str):
    """Serve sample, upload, or processed images safely without path traversal."""
    ctx = current_app.extensions["peoplx"]
    img_svc = ctx["image_service"]

    dir_map = {
        "samples": img_svc.samples_dir,
        "uploads": img_svc.uploads_dir,
        "processed": img_svc.processed_dir,
    }
    base_dir = dir_map.get(category)
    if base_dir is None:
        abort(404)

    safe_path = img_svc.resolve_safe_path(base_dir, filename)
    if safe_path is None or not safe_path.is_file():
        abort(404)

    return send_from_directory(str(base_dir.resolve()), safe_path.name)
