"""Real-time Object Detection (YOLOv8) and Tracking (SORT) OpenCV pipeline."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Set, Tuple
import cv2
import numpy as np

from detector import YOLODetector
from sort_tracker import Sort

# Deterministic palette for track IDs
PALETTE = [
    (56, 189, 248),
    (34, 197, 94),
    (251, 146, 60),
    (168, 85, 247),
    (244, 63, 94),
    (250, 204, 21),
    (45, 212, 191),
]


@dataclass(frozen=True)
class PipelineSummary:
    frames_processed: int
    total_detections: int
    unique_track_ids: int
    class_counts: Dict[str, int]
    avg_fps: float
    output_video: str | None


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    return PALETTE[track_id % len(PALETTE)]


def annotate_frame(
    frame: np.ndarray,
    tracks: np.ndarray,
    class_names: Dict[int, str],
    trails: Dict[int, deque],
    fps: float,
) -> np.ndarray:
    """Draw bounding boxes, class labels, tracking IDs, motion trails, and HUD overlay."""
    annotated = frame.copy()

    for trk in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in trk[:4]]
        track_id = int(trk[4])
        score = float(trk[5])
        class_id = int(trk[6])
        label_name = class_names.get(class_id, "object")
        color = _color_for_id(track_id)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        trails[track_id].append((cx, cy))
        pts = list(trails[track_id])
        for i in range(1, len(pts)):
            cv2.line(annotated, pts[i - 1], pts[i], color, 2)

        label = f"ID #{track_id} | {label_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top_y = max(th + 8, y1)
        cv2.rectangle(annotated, (x1, top_y - th - 8), (x1 + tw + 8, top_y), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, top_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    hud = f"YOLOv8 + SORT | Active Tracks: {len(tracks)} | FPS: {fps:.1f}"
    cv2.rectangle(annotated, (10, 10), (470, 42), (15, 23, 42), -1)
    cv2.putText(
        annotated,
        hud,
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    return annotated


def run_pipeline(
    source: str | int = 0,
    output_path: str | None = None,
    model_path: str = "yolov8n.pt",
    conf: float = 0.35,
    display: bool = True,
    max_frames: int | None = None,
    snapshot_path: str | None = None,
) -> PipelineSummary:
    """Capture video frames, run YOLOv8 detection + SORT tracking, and render output."""
    cap_source: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 24.0

    writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    detector = YOLODetector(model_path=model_path, conf_threshold=conf)
    tracker = Sort(max_age=15, min_hits=2, iou_threshold=0.3)
    trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=20))

    frames_processed = 0
    total_detections = 0
    seen_ids: Set[int] = set()
    class_track_ids: Dict[str, Set[int]] = defaultdict(set)
    start_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frames_processed += 1
            detections = detector.detect(frame)
            total_detections += len(detections)
            tracks = tracker.update(detections)

            for trk in tracks:
                tid = int(trk[4])
                cid = int(trk[6])
                seen_ids.add(tid)
                cname = detector.class_names.get(cid, "object")
                class_track_ids[cname].add(tid)

            elapsed = max(1e-6, time.perf_counter() - start_time)
            live_fps = frames_processed / elapsed
            annotated = annotate_frame(frame, tracks, detector.class_names, trails, live_fps)

            if writer is not None:
                writer.write(annotated)

            if snapshot_path and frames_processed == 20:
                Path(snapshot_path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(snapshot_path, annotated)

            if display:
                cv2.imshow("CodeAlpha - Object Detection & Tracking (Press Q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if max_frames and frames_processed >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    total_elapsed = max(1e-6, time.perf_counter() - start_time)
    return PipelineSummary(
        frames_processed=frames_processed,
        total_detections=total_detections,
        unique_track_ids=len(seen_ids),
        class_counts={k: len(v) for k, v in class_track_ids.items()},
        avg_fps=round(frames_processed / total_elapsed, 2),
        output_video=output_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CodeAlpha Task 4: YOLOv8 + SORT Object Tracking")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to video file")
    parser.add_argument("--output", default=None, help="Optional path to save annotated MP4")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights path")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI window")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--snapshot", default=None, help="Optional path to save a sample annotated frame")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = run_pipeline(
        source=args.source,
        output_path=args.output,
        model_path=args.model,
        conf=args.conf,
        display=not args.no_display,
        max_frames=args.max_frames,
        snapshot_path=args.snapshot,
    )
    print("Tracking Summary:", summary)
