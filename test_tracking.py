"""Automated unit tests for SORT tracking and frame annotation."""

from __future__ import annotations

from collections import defaultdict, deque
import numpy as np

from app import app
from sort_tracker import Sort, iou_batch
from video_pipeline import annotate_frame


def test_iou_batch_identical_and_disjoint():
    box_a = np.array([[10, 10, 50, 50]], dtype=np.float32)
    box_b = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32)
    ious = iou_batch(box_a, box_b)
    assert np.isclose(ious[0, 0], 1.0)
    assert np.isclose(ious[0, 1], 0.0)


def test_sort_maintains_consistent_track_ids_across_frames():
    tracker = Sort(max_age=5, min_hits=1, iou_threshold=0.3)

    # Two objects moving smoothly across 5 frames
    frame1 = np.array([[20, 20, 80, 100, 0.95, 0], [200, 50, 280, 150, 0.90, 2]], dtype=np.float32)
    tracks1 = tracker.update(frame1)
    assert len(tracks1) == 2
    initial_ids = sorted(int(t[4]) for t in tracks1)

    for step in range(1, 5):
        offset = step * 6
        dets = np.array(
            [
                [20 + offset, 20, 80 + offset, 100, 0.94, 0],
                [200 + offset, 50, 280 + offset, 150, 0.91, 2],
            ],
            dtype=np.float32,
        )
        tracks = tracker.update(dets)
        assert sorted(int(t[4]) for t in tracks) == initial_ids


def test_annotate_frame_draws_without_error():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = np.array([[50.0, 60.0, 180.0, 220.0, 1.0, 0.88, 0.0]], dtype=np.float32)
    trails = defaultdict(lambda: deque(maxlen=20))
    annotated = annotate_frame(frame, tracks, {0: "person"}, trails, fps=30.0)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0


def test_tracking_web_ui_renders():
    app.config["TESTING"] = True
    with app.test_client() as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"Object Detection" in resp.data
