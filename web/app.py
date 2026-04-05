# web/app.py  — full corrected file
"""
Flask + Flask-SocketIO web server using threading mode (no eventlet).
"""

import threading
import time
import csv
import io
from pathlib import Path
from flask import Flask, render_template, Response, jsonify, send_file
from flask_socketio import SocketIO
import os, uuid, tempfile
from flask import request

app = Flask(__name__, template_folder="templates",
            static_folder="static")
app.config["SECRET_KEY"] = "cctv_secret"

# threading mode — drop eventlet entirely, no deprecation warning
socketio = SocketIO(app, cors_allowed_origins="*",
                    async_mode="threading")

_state = {
    "frame_jpeg": b"",
    "latest":     {},
    "history":    [],
    "events":     [],
    "lock":       threading.Lock(),
}


def push_frame(jpeg_bytes: bytes, stats: dict,
               events: list[str]) -> None:
    with _state["lock"]:
        _state["frame_jpeg"] = jpeg_bytes
        _state["latest"]     = stats
        _state["history"].append(stats)
        if len(_state["history"]) > 300:
            _state["history"].pop(0)
        if events:
            _state["events"] = (events + _state["events"])[:50]
    # Emit immediately when new data arrives
    socketio.emit("frame_stats", {
        "stats":  stats,
        "events": _state["events"][:10],
    })


@app.route("/")
def index():
    return render_template("index.html")


def _generate_mjpeg():
    while True:
        with _state["lock"]:
            frame = _state["frame_jpeg"]
        if frame:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" +
                   frame + b"\r\n")
        time.sleep(0.033)


@app.route("/video_feed")
def video_feed():
    return Response(_generate_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
def api_stats():
    with _state["lock"]:
        return jsonify(_state["latest"])


@app.route("/api/history")
def api_history():
    with _state["lock"]:
        return jsonify(_state["history"][-60:])


@app.route("/api/events")
def api_events():
    with _state["lock"]:
        return jsonify(_state["events"])


@app.route("/api/export")
def api_export():
    with _state["lock"]:
        history = list(_state["history"])
    if not history:
        return jsonify({"error": "no data"}), 404

    buf    = io.StringIO()
    keys   = ["time", "fps", "human", "vehicle",
               "animal", "bird", "object"]
    writer = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    for row in history:
        flat = {"time": row.get("time", ""),
                "fps":  row.get("fps",  0),
                **row.get("counts", {})}
        writer.writerow(flat)

    buf.seek(0)
    return send_file(
        io.BytesIO(buf.read().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="cctv_session.csv",
    )


def start_server(host: str = "0.0.0.0",
                 port: int = 5000) -> None:
    """Start Flask-SocketIO in a background daemon thread."""
    t = threading.Thread(
        target=lambda: socketio.run(
            app, host=host, port=port,
            debug=False, use_reloader=False,
            allow_unsafe_werkzeug=True),   # required for threading mode
        daemon=True,
    )
    t.start()
    print(f"[WebUI] Dashboard → http://localhost:{port}")

    # ── Pipeline controller (set by main.py after start) ─────────────────
_pipeline_controller = None   # will be set to a PipelineController instance

def set_pipeline_controller(ctrl):
    global _pipeline_controller
    _pipeline_controller = ctrl


# ── New routes  (add after existing routes) ──────────────────────────
@app.route("/api/set_source", methods=["POST"])
def api_set_source():
    data   = request.get_json(force=True)
    source = data.get("source", "")
    if not source:
        return jsonify({"ok": False, "error": "no source"})
    if _pipeline_controller is None:
        return jsonify({"ok": False, "error": "pipeline not ready"})
    ok, err = _pipeline_controller.set_source(source)
    return jsonify({"ok": ok, "error": err})


@app.route("/api/upload_video", methods=["POST"])
def api_upload_video():
    if "video" not in request.files:
        return jsonify({"ok": False, "error": "no file"})
    f    = request.files["video"]
    ext  = os.path.splitext(f.filename)[1] or ".mp4"
    path = os.path.join(tempfile.gettempdir(),
                        f"cctv_upload_{uuid.uuid4().hex}{ext}")
    f.save(path)
    if _pipeline_controller is None:
        return jsonify({"ok": False, "error": "pipeline not ready"})
    ok, err = _pipeline_controller.set_source(path)
    return jsonify({"ok": ok, "error": err})