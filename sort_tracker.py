"""SORT (Simple Online and Realtime Tracking) implementation using Kalman Filter & Hungarian matching."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of [x1, y1, x2, y2] boxes."""
    if len(bb_test) == 0 or len(bb_gt) == 0:
        return np.empty((len(bb_test), len(bb_gt)), dtype=np.float32)

    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    union = area_test + area_gt - wh
    return np.where(union > 0, wh / union, 0.0)


def convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, area, aspect_ratio] column vector."""
    w = max(1e-6, float(bbox[2] - bbox[0]))
    h = max(1e-6, float(bbox[3] - bbox[1]))
    x = float(bbox[0]) + w / 2.0
    y = float(bbox[1]) + h / 2.0
    s = w * h
    r = w / h
    return np.array([x, y, s, r], dtype=np.float32).reshape((4, 1))


def convert_x_to_bbox(x: np.ndarray) -> np.ndarray:
    """Convert Kalman state [cx, cy, area, aspect_ratio, ...] to [x1, y1, x2, y2]."""
    area = max(1e-6, float(x[2, 0]))
    ratio = max(1e-6, float(x[3, 0]))
    w = np.sqrt(area * ratio)
    h = area / max(1e-6, w)
    cx, cy = float(x[0, 0]), float(x[1, 0])
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float32)


class KalmanBoxTracker:
    """Tracks an individual bounding box with a constant-velocity Kalman Filter."""

    count = 0

    def __init__(self, bbox: np.ndarray, class_id: int = -1, score: float = 0.0) -> None:
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kf.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.class_id = int(class_id)
        self.score = float(score)

    def update(self, bbox: np.ndarray, class_id: int = -1, score: float = 0.0) -> None:
        """Update Kalman state with a matched detection."""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))
        if class_id >= 0:
            self.class_id = int(class_id)
        self.score = float(score)

    def predict(self) -> np.ndarray:
        """Advance state by one frame and return predicted [x1, y1, x2, y2]."""
        if self.kf.x[6, 0] + self.kf.x[2, 0] <= 0:
            self.kf.x[6, 0] = 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return convert_x_to_bbox(self.kf.x)

    def get_state(self) -> np.ndarray:
        """Return current bounding box estimate [x1, y1, x2, y2]."""
        return convert_x_to_bbox(self.kf.x)


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match detections to predicted tracker boxes using Hungarian algorithm on IoU."""
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections), dtype=int),
            np.empty((0,), dtype=int),
        )
    if len(detections) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.arange(len(trackers), dtype=int),
        )

    iou_matrix = iou_batch(detections[:, :4], trackers[:, :4])
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    matched_indices: List[List[int]] = []
    unmatched_detections = set(range(len(detections)))
    unmatched_trackers = set(range(len(trackers)))

    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matched_indices.append([int(r), int(c)])
            unmatched_detections.discard(int(r))
            unmatched_trackers.discard(int(c))

    matches = (
        np.array(matched_indices, dtype=int)
        if matched_indices
        else np.empty((0, 2), dtype=int)
    )
    return (
        matches,
        np.array(sorted(unmatched_detections), dtype=int),
        np.array(sorted(unmatched_trackers), dtype=int),
    )


class Sort:
    """Multi-object SORT tracker maintaining persistent IDs across video frames."""

    def __init__(self, max_age: int = 15, min_hits: int = 2, iou_threshold: float = 0.3) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

    def update(self, detections: np.ndarray) -> np.ndarray:
        """Update tracker with detections shaped (N, 6): [x1, y1, x2, y2, score, class_id].

        Returns active tracks shaped (M, 7): [x1, y1, x2, y2, track_id, score, class_id].
        """
        self.frame_count += 1
        if detections is None or len(detections) == 0:
            det_arr = np.empty((0, 6), dtype=np.float32)
        else:
            det_arr = np.asarray(detections, dtype=np.float32)
            if det_arr.ndim == 1:
                det_arr = det_arr.reshape(1, -1)
            if det_arr.shape[1] == 5:
                zeros = np.full((det_arr.shape[0], 1), -1.0, dtype=np.float32)
                det_arr = np.hstack([det_arr, zeros])

        trks = np.zeros((len(self.trackers), 4), dtype=np.float32)
        to_del: List[int] = []
        for idx, tracker in enumerate(self.trackers):
            pos = tracker.predict()
            trks[idx] = pos
            if np.any(np.isnan(pos)):
                to_del.append(idx)

        for idx in reversed(to_del):
            self.trackers.pop(idx)
            trks = np.delete(trks, idx, axis=0)

        matched, unmatched_dets, _ = associate_detections_to_trackers(
            det_arr, trks, self.iou_threshold
        )

        for det_idx, trk_idx in matched:
            row = det_arr[det_idx]
            self.trackers[trk_idx].update(row[:4], class_id=int(row[5]), score=float(row[4]))

        for det_idx in unmatched_dets:
            row = det_arr[det_idx]
            self.trackers.append(
                KalmanBoxTracker(row[:4], class_id=int(row[5]), score=float(row[4]))
            )

        outputs: List[List[float]] = []
        for idx in range(len(self.trackers) - 1, -1, -1):
            trk = self.trackers[idx]
            if trk.time_since_update < 1 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                box = trk.get_state()
                outputs.append(
                    [
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                        float(trk.id),
                        float(trk.score),
                        float(trk.class_id),
                    ]
                )
            if trk.time_since_update > self.max_age:
                self.trackers.pop(idx)

        if not outputs:
            return np.empty((0, 7), dtype=np.float32)
        return np.array(outputs, dtype=np.float32)
