"""Generate a realistic moving-object demo video using Ultralytics sample imagery."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import ultralytics


def build_demo_video(output_path: str | Path, num_frames: int = 45) -> Path:
    """Create a smooth panning/zooming MP4 from Ultralytics' bundled bus.jpg test image."""
    assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
    bus_img_path = assets_dir / "bus.jpg"
    if not bus_img_path.exists():
        raise FileNotFoundError(f"Expected bundled sample image at {bus_img_path}")

    img = cv2.imread(str(bus_img_path))
    h, w = img.shape[:2]

    out_w, out_h = 640, 480
    crop_w = int(w * 0.85)
    crop_h = int(h * 0.85)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, 15.0, (out_w, out_h))

    max_dx = max(1, w - crop_w)
    max_dy = max(1, h - crop_h)

    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        x0 = int(t * max_dx)
        y0 = int((1.0 - t) * max_dy * 0.5)
        crop = img[y0 : y0 + crop_h, x0 : x0 + crop_w]
        frame = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        writer.write(frame)

    writer.release()
    return out_file


if __name__ == "__main__":
    dest = Path(__file__).parent / "demo_input.mp4"
    result = build_demo_video(dest)
    print(f"Created demo video at: {result}")
