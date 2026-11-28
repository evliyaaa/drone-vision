"""One detector interface for YOLO26 and RF-DETR, plus sliced (tiled) inference for either.

Every detector takes a list of BGR frames (OpenCV order) and returns one `Dets` per frame,
with class indices in the YOLO / VisDrone order of `common.VISDRONE_NAMES` (0-9).

    det = load_detector("weights/best.pt")                       # YOLO26
    det = load_detector("weights/rfdetr_best.pth")               # RF-DETR (picked by the .pth extension)
    det = load_detector("weights/rfdetr_best.pth", sliced=True)  # + sliced inference
    dets = det.predict([frame])[0]

Sliced inference follows the SAHI idea (Akyon et al., ICIP 2022): run the detector on
overlapping full-resolution tiles plus the downscaled full frame, shift the tile boxes
back to frame coordinates and merge everything with class-wise NMS. Drone frames are
1-2k px wide, so at 640 px input a 20 px pedestrian shrinks to 7-10 px; on a tile it stays 20 px.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision

from common import VISDRONE_NAMES

NAME_TO_IDX = {n: i for i, n in enumerate(VISDRONE_NAMES)}
RFDETR_CLASSES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


@dataclass
class Dets:
    xyxy: np.ndarray  # (N, 4) float32, pixels
    conf: np.ndarray  # (N,) float32
    cls: np.ndarray  # (N,) int64, VisDrone index 0-9

    @staticmethod
    def empty() -> "Dets":
        return Dets(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.conf)

    def take(self, idx) -> "Dets":
        return Dets(self.xyxy[idx], self.conf[idx], self.cls[idx])

    def shifted(self, dx: float, dy: float) -> "Dets":
        return Dets(self.xyxy + np.array([dx, dy, dx, dy], np.float32), self.conf, self.cls)

    @staticmethod
    def concat(items: list["Dets"]) -> "Dets":
        items = [d for d in items if len(d)]
        if not items:
            return Dets.empty()
        return Dets(np.concatenate([d.xyxy for d in items]), np.concatenate([d.conf for d in items]),
                    np.concatenate([d.cls for d in items]))

    def top(self, k: int) -> "Dets":
        return self.take(np.argsort(-self.conf)[:k]) if len(self) > k else self


class YoloDetector:
    kind = "yolo"

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.25, device=None, max_det: int = 300):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.imgsz, self.conf, self.device, self.max_det = imgsz, conf, device, max_det
        # Exported models (.onnx, OpenVINO) have a fixed batch of 1.
        self.batch = 16 if str(weights).endswith(".pt") else 1

    def predict(self, frames: list[np.ndarray]) -> list[Dets]:
        out = []
        for i in range(0, len(frames), self.batch):
            results = self.model.predict(frames[i : i + self.batch], imgsz=self.imgsz, conf=self.conf,
                                         max_det=self.max_det, device=self.device, verbose=False)
            for r in results:
                b = r.boxes
                if b is None or len(b) == 0:
                    out.append(Dets.empty())
                    continue
                out.append(Dets(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                                b.cls.cpu().numpy().astype(np.int64)))
        return out


class RFDETRDetector:
    """Fine-tuned RF-DETR checkpoint (checkpoint_best_total.pth). Needs `pip install rfdetr`."""

    kind = "rfdetr"

    def __init__(self, weights: str, size: str = "small", imgsz: int | None = None, conf: float = 0.25,
                 max_det: int = 300):
        import rfdetr

        self.model = None
        # RF-DETR >= 1.12 stores the architecture in the checkpoint; older checkpoints need the class.
        if hasattr(rfdetr, "RFDETR") and hasattr(rfdetr.RFDETR, "from_checkpoint"):
            try:
                self.model = rfdetr.RFDETR.from_checkpoint(str(weights))
            except Exception as e:  # noqa: BLE001 - fall back to the explicit class below
                print(f"RFDETR.from_checkpoint failed ({e}); loading as {RFDETR_CLASSES[size]}")
        if self.model is None:
            kwargs = {"pretrain_weights": str(weights)}
            if imgsz:
                kwargs["resolution"] = imgsz
            self.model = getattr(rfdetr, RFDETR_CLASSES[size])(**kwargs)
        self.conf, self.max_det = conf, max_det
        self._batch_ok = True

    def _predict_raw(self, rgb: list[np.ndarray]):
        if len(rgb) > 1 and self._batch_ok:
            try:
                out = self.model.predict(rgb, threshold=self.conf)
                if isinstance(out, (list, tuple)) and len(out) == len(rgb):
                    return list(out)
            except Exception:  # noqa: BLE001 - this version has no list input; go one by one
                pass
            self._batch_ok = False
        return [self.model.predict(im, threshold=self.conf) for im in rgb]

    def predict(self, frames: list[np.ndarray]) -> list[Dets]:
        rgb = [np.ascontiguousarray(f[:, :, ::-1]) for f in frames]  # RF-DETR expects RGB
        return [self._convert(d) for d in self._predict_raw(rgb)]

    def _convert(self, d) -> Dets:
        xyxy = np.asarray(d.xyxy, np.float32).reshape(-1, 4)
        if len(xyxy) == 0:
            return Dets.empty()
        conf = np.asarray(d.confidence if d.confidence is not None else np.ones(len(xyxy)), np.float32)
        cls = np.asarray(d.class_id, np.int64)
        # Map by class name when available, so an id offset in the checkpoint can't silently shuffle classes.
        names = (d.data or {}).get("class_name") if hasattr(d, "data") else None
        if names is not None and len(names) == len(xyxy):
            mapped = [NAME_TO_IDX.get(str(n)) for n in names]
            if all(m is not None for m in mapped):
                cls = np.asarray(mapped, np.int64)
        keep = (cls >= 0) & (cls < len(VISDRONE_NAMES))
        return Dets(xyxy[keep], conf[keep], cls[keep]).top(self.max_det)


def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1 - overlap)))
    return sorted(set(list(range(0, length - tile, step)) + [length - tile]))


def nms_merge(dets: Dets, iou: float, max_det: int) -> Dets:
    if len(dets) == 0:
        return dets
    keep = torchvision.ops.batched_nms(torch.from_numpy(dets.xyxy).float(), torch.from_numpy(dets.conf).float(),
                                       torch.from_numpy(dets.cls), iou)
    return dets.take(keep.numpy()).top(max_det)


class SlicedDetector:
    """Wrap any detector with tiled inference: overlapping tiles + optional full frame, merged by NMS."""

    def __init__(self, base, tile: int = 640, overlap: float = 0.2, full_frame: bool = True, iou: float = 0.5,
                 max_det: int = 500, batch: int = 8):
        self.base, self.tile, self.overlap, self.full_frame = base, tile, overlap, full_frame
        self.iou, self.max_det, self.batch = iou, max_det, batch
        self.kind = f"{base.kind}-sliced"

    def _drop_cut(self, d: Dets, x: int, y: int, w: int, h: int, margin: float = 2.0) -> Dets:
        """Drop boxes touching a tile edge that is inside the frame: those objects are cut in half here,
        and appear whole in the overlapping neighbour tile (small ones) or the full-frame pass (large ones)."""
        if len(d) == 0 or not self.full_frame:
            return d
        tw, th = min(self.tile, w - x), min(self.tile, h - y)
        b = d.xyxy
        cut = ((b[:, 0] <= margin) & (x > 0)) | ((b[:, 1] <= margin) & (y > 0)) \
            | ((b[:, 2] >= tw - margin) & (x + tw < w)) | ((b[:, 3] >= th - margin) & (y + th < h))
        return d.take(~cut)

    def predict(self, frames: list[np.ndarray]) -> list[Dets]:
        out = []
        for f in frames:
            h, w = f.shape[:2]
            offsets = [(x, y) for y in tile_starts(h, self.tile, self.overlap) for x in tile_starts(w, self.tile, self.overlap)]
            crops = [np.ascontiguousarray(f[y : y + self.tile, x : x + self.tile]) for x, y in offsets]
            parts = []
            for i in range(0, len(crops), self.batch):
                parts += self.base.predict(crops[i : i + self.batch])
            if len(offsets) > 1:
                parts = [self._drop_cut(d, x, y, w, h) for d, (x, y) in zip(parts, offsets)]
            parts = [d.shifted(x, y) for d, (x, y) in zip(parts, offsets)]
            if self.full_frame and len(offsets) > 1:
                parts += self.base.predict([f])  # keeps large objects that tiles cut in half
            out.append(nms_merge(Dets.concat(parts), self.iou, self.max_det))
        return out


def detector_kind(weights: str | Path) -> str:
    return "rfdetr" if str(weights).endswith(".pth") else "yolo"


def load_detector(weights: str | Path, imgsz: int = 640, conf: float = 0.25, device=None, max_det: int = 300,
                  rfdetr_size: str = "small", sliced: bool = False, tile: int | None = None,
                  overlap: float = 0.2, slice_iou: float = 0.5):
    """YOLO for .pt / .onnx / OpenVINO, RF-DETR for .pth. `sliced=True` adds tiled inference."""
    if detector_kind(weights) == "rfdetr":
        meta_file = Path(weights).with_suffix(".json")  # written by train_rfdetr.py
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            rfdetr_size, imgsz = meta.get("size", rfdetr_size), meta.get("resolution", imgsz)
        det = RFDETRDetector(str(weights), size=rfdetr_size, imgsz=imgsz, conf=conf, max_det=max_det)
    else:
        det = YoloDetector(str(weights), imgsz=imgsz, conf=conf, device=device, max_det=max_det)
    if sliced:
        det = SlicedDetector(det, tile=tile or imgsz, overlap=overlap, iou=slice_iou, max_det=max(max_det, 500))
    return det
