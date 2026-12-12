"""Dedicated Flask web application for CodeAlpha Task 4 (YOLOv8 + SORT Object Tracking)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import tempfile

from flask import Flask, jsonify, render_template, request, send_file

from create_demo_video import build_demo_video
from video_pipeline import run_pipeline

APP_DIR = Path(__file__).resolve().parent
app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    """Render the Object Detection & Tracking web interface."""
    return render_template("index.html")


@app.route("/api/detect/sample", methods=["POST"])
def api_detect_sample():
    """Run YOLOv8 + SORT on the sample street video."""
    demo_in = APP_DIR / "demo_input.mp4"
    demo_out = APP_DIR / "demo_output.mp4"
    demo_snap = APP_DIR / "demo_frame.png"
    model_path = APP_DIR / "yolov8n.pt"

    if not demo_in.exists():
        build_demo_video(demo_in)

    summary = run_pipeline(
        source=str(demo_in),
        output_path=str(demo_out),
        model_path=str(model_path if model_path.exists() else "yolov8n.pt"),
        display=False,
        snapshot_path=str(demo_snap),
    )
    return jsonify(
        {
            "summary": asdict(summary),
            "snapshot_url": "/api/detect/snapshot",
            "video_url": "/api/detect/video?file=demo_output.mp4",
        }
    )


@app.route("/api/detect/upload", methods=["POST"])
def api_detect_upload():
    """Run YOLOv8 + SORT on a user-uploaded video file."""
    uploaded = request.files.get("video")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Please select a video file (.mp4, .avi, .mov)."}), 400

    suffix = Path(uploaded.filename).suffix or ".mp4"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_in = Path(tmpdir) / f"input{suffix}"
        uploaded.save(tmp_in)

        out_video = APP_DIR / "uploaded_output.mp4"
        out_snap = APP_DIR / "demo_frame.png"
        model_path = APP_DIR / "yolov8n.pt"

        summary = run_pipeline(
            source=str(tmp_in),
            output_path=str(out_video),
            model_path=str(model_path if model_path.exists() else "yolov8n.pt"),
            display=False,
            max_frames=120,
            snapshot_path=str(out_snap),
        )
        return jsonify(
            {
                "summary": asdict(summary),
                "snapshot_url": "/api/detect/snapshot",
                "video_url": "/api/detect/video?file=uploaded_output.mp4",
            }
        )


@app.route("/api/detect/snapshot", methods=["GET"])
def api_detect_snapshot():
    """Serve the latest annotated detection frame."""
    snap = APP_DIR / "demo_frame.png"
    if not snap.exists():
        return jsonify({"error": "No snapshot generated yet."}), 404
    return send_file(snap, mimetype="image/png")


@app.route("/api/detect/video", methods=["GET"])
def api_detect_video():
    """Download the annotated MP4 output video."""
    fname = request.args.get("file", "demo_output.mp4")
    if fname not in {"demo_output.mp4", "uploaded_output.mp4"}:
        return jsonify({"error": "Invalid video file."}), 400
    target = APP_DIR / fname
    if not target.exists():
        return jsonify({"error": "Annotated video not generated yet."}), 404
    return send_file(target, mimetype="video/mp4", as_attachment=True, download_name=fname)


@app.route("/api/detect/webcam", methods=["POST"])
def api_detect_webcam():
    """Launch OpenCV live webcam detection and tracking window."""
    model_path = APP_DIR / "yolov8n.pt"
    subprocess.Popen(
        [
            sys.executable,
            str(APP_DIR / "video_pipeline.py"),
            "--source",
            "0",
            "--model",
            str(model_path if model_path.exists() else "yolov8n.pt"),
        ],
        cwd=str(APP_DIR),
    )
    return jsonify({"status": "Live webcam window launched (press Q in the OpenCV window to quit)."})


if __name__ == "__main__":
    print("CodeAlpha Task 4 — Object Detection & Tracking running at http://127.0.0.1:5003")
    app.run(host="127.0.0.1", port=5003, debug=False)
