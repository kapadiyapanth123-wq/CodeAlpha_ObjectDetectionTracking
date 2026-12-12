"""Pre-trained YOLOv8 object detector wrapper."""

from __future__ import annotations

from typing import Dict
import numpy as np
from ultralytics import YOLO


class YOLODetector:
    """Runs pre-trained YOLOv8 inference on OpenCV BGR frames."""

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.class_names: Dict[int, str] = dict(self.model.names)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Detect objects in a BGR frame.

        Returns ndarray of shape (N, 6): [x1, y1, x2, y2, score, class_id].
        """
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy().reshape(-1, 1)
        cls = boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, conf, cls]).astype(np.float32)
