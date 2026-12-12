# CodeAlpha_ObjectDetectionTracking

**CodeAlpha Artificial Intelligence Internship — Task 4: Object Detection and Tracking**

A real-time Computer Vision application combining **OpenCV**, pre-trained **YOLOv8** (`ultralytics`), and a **SORT** (Simple Online and Realtime Tracking) Kalman Filter + Hungarian IoU tracker, complete with a dedicated Flask web UI and CLI webcam/video pipeline.

---

## Features
- **Dedicated Web Interface (`app.py`):** Run YOLOv8 + SORT on the sample street video, upload custom `.mp4`/`.avi`/`.mov` videos, download annotated `.mp4` outputs, or launch a live webcam window from **`http://127.0.0.1:5003`**.
- **Pre-Trained YOLOv8 Detection (`detector.py`):** Real-time bounding box, class ID, and confidence extraction using `yolov8n.pt`.
- **SORT Multi-Object Tracking (`sort_tracker.py`):** 7-state constant-velocity Kalman Filter (`filterpy`) + Hungarian optimal assignment (`scipy.optimize.linear_sum_assignment`) for persistent Track IDs across frames.
- **Annotated Output Rendering (`video_pipeline.py`):** Draws color-coded bounding boxes, class labels, confidence scores, `ID #` tags, motion trails, and live FPS HUD.
- **Verified Test Suite:** Automated `pytest` coverage for IoU computation, multi-frame track ID persistence, frame annotation, and web UI rendering.

---

## Project Structure
```text
CodeAlpha_ObjectDetectionTracking/
├── app.py                   # Flask web UI & video processing endpoints
├── detector.py              # YOLOv8 object detector wrapper
├── sort_tracker.py          # SORT tracker (Kalman Filter + Hungarian IoU matching)
├── video_pipeline.py        # OpenCV capture, detection, tracking & HUD renderer
├── create_demo_video.py     # Generates sample street scene MP4 for testing
├── templates/
│   └── index.html           # Web UI for demo, video upload & webcam launch
├── test_tracking.py         # Automated pytest test suite
├── run.bat                  # 1-click Windows launcher (opens http://127.0.0.1:5003)
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Web Application
```bash
python app.py
```
Open **`http://127.0.0.1:5003`** in your browser (or double-click `run.bat` on Windows).

### 3. CLI Usage & Tests
```bash
# Live webcam detection + tracking (press Q to quit)
python video_pipeline.py --source 0

# Generate sample video & process headless
python create_demo_video.py
python video_pipeline.py --source demo_input.mp4 --output demo_output.mp4 --no-display

# Run tests
pytest -v
```

---

## Sample Output
```text
Tracking Summary: PipelineSummary(
    frames_processed=45,
    total_detections=168,
    unique_track_ids=6,
    class_counts={'truck': 1, 'person': 4, 'bus': 2},
    avg_fps=15.04,
    output_video='demo_output.mp4'
)
```

---

## Author
- **GitHub:** [@kapadiyapanth123-wq](https://github.com/kapadiyapanth123-wq)
- **Program:** CodeAlpha Artificial Intelligence Internship
