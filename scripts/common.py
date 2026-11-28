"""Shared helpers: VisDrone class names, frame readers and MOT file I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

# YOLO class index -> name (VisDrone category id = YOLO index + 1)
VISDRONE_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

# The official VisDrone MOT benchmark scores these five classes only.
MOT_EVAL_YOLO_CLASSES = [0, 3, 4, 5, 8]  # pedestrian, car, van, truck, bus

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def iter_frames(source: str | Path, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_number starting at 1, BGR frame) from a video file or a folder of images."""
    source = Path(source)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not files:
            raise FileNotFoundError(f"No images found in {source}")
        for i, f in enumerate(files, start=1):
            if max_frames and i > max_frames:
                break
            frame = cv2.imread(str(f))
            if frame is None:
                raise IOError(f"Could not read {f}")
            yield i, frame
    elif source.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise IOError(f"Could not open video {source}")
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if max_frames and i > max_frames:
                break
            yield i, frame
        cap.release()
    else:
        raise ValueError(f"Source must be a video file or a folder of images: {source}")


def read_mot_file(path: str | Path) -> np.ndarray:
    """Read a MOT-style CSV (frame,id,x,y,w,h,score,class,...) into an (N, >=8) float array."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 10), dtype=np.float64)
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    return data


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes in [x, y, w, h] format. a: (N,4), b: (M,4) -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / union, 0.0)
