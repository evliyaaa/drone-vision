"""Evaluate a detector on VisDrone val with COCO metrics, including small / medium / large AP.

Small objects (< 32x32 px) are the hard part of drone imagery, so the README reports
them separately instead of hiding them inside one mAP number.

Works for every detector in this repo (YOLO26 .pt / .onnx, RF-DETR .pth), with or without
sliced inference, so every row of the README comparison table comes from the same code.

Examples:
    python scripts/eval_detection.py --weights weights/best.pt --data-dir datasets/VisDrone --split val
    python scripts/eval_detection.py --weights weights/best.pt --sliced --out results/detection_yolo26s_sliced.json
    python scripts/eval_detection.py --weights weights/rfdetr_best.pth --out results/detection_rfdetr.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import cv2

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from common import VISDRONE_NAMES
from detectors import load_detector

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def build_coco_gt(images: list[Path], labels_dir: Path) -> dict:
    """Convert YOLO txt labels to a COCO ground-truth dict (pixel coordinates)."""
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n} for i, n in enumerate(VISDRONE_NAMES)],
    }
    ann_id = 1
    for img_id, img_path in enumerate(images, start=1):
        w, h = Image.open(img_path).size
        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        label_file = labels_dir / f"{img_path.stem}.txt"
        if not label_file.exists():
            continue
        for line in label_file.read_text().strip().splitlines():
            if not line.strip():
                continue
            c, xc, yc, bw, bh = line.split()[:5]
            bw_px, bh_px = float(bw) * w, float(bh) * h
            x0, y0 = float(xc) * w - bw_px / 2, float(yc) * h - bh_px / 2
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": int(c),
                "bbox": [x0, y0, bw_px, bh_px], "area": bw_px * bh_px, "iscrowd": 0,
            })
            ann_id += 1
    return coco


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data-dir", default="datasets/VisDrone", help="VisDrone root with images/<split> and labels/<split>")
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001, help="Low threshold so the PR curve is complete")
    p.add_argument("--max-det", type=int, default=500, help="VisDrone images are crowded; 500 matches the official toolkit")
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N images (quick test)")
    p.add_argument("--sliced", action="store_true", help="Sliced inference: overlapping tiles + full frame, merged by NMS")
    p.add_argument("--tile", type=int, default=None, help="Tile size in px (default: --imgsz)")
    p.add_argument("--overlap", type=float, default=0.2, help="Tile overlap ratio")
    p.add_argument("--rfdetr-size", default="small", help="Only for RF-DETR checkpoints without metadata")
    p.add_argument("--name", default=None, help="Row name for the comparison table (default: from weights)")
    p.add_argument("--out", default="results/detection_yolo26s.json")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    img_dir, lbl_dir = data_dir / "images" / args.split, data_dir / "labels" / args.split
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"No images in {img_dir}")

    gt_dict = build_coco_gt(images, lbl_dir)
    name_to_id = {im["file_name"]: im["id"] for im in gt_dict["images"]}

    detector = load_detector(args.weights, imgsz=args.imgsz, conf=args.conf, device=args.device,
                             max_det=args.max_det, rfdetr_size=args.rfdetr_size, sliced=args.sliced,
                             tile=args.tile, overlap=args.overlap)
    dets, seconds = [], 0.0
    for i in range(0, len(images), args.batch):
        chunk = images[i : i + args.batch]
        frames = [cv2.imread(str(x)) for x in chunk]
        t0 = time.perf_counter()
        preds = detector.predict(frames)
        seconds += time.perf_counter() - t0
        for img_path, d in zip(chunk, preds):
            img_id = name_to_id[img_path.name]
            for (x1, y1, x2, y2), s, c in zip(d.xyxy, d.conf, d.cls):
                dets.append({"image_id": img_id, "category_id": int(c),
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
        print(f"\rPredicted {min(i + args.batch, len(images))}/{len(images)} images", end="", flush=True)
    print()

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets) if dets else None
    if coco_dt is None:
        raise SystemExit("Model produced no detections.")

    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.maxDets = [1, 100, args.max_det]
    ev.evaluate()
    ev.accumulate()
    # Read the numbers straight from the accumulated arrays so every metric uses
    # maxDets=args.max_det (pycocotools' printed summary mixes 100 and 500).
    precision = ev.eval["precision"]  # [T(iou), R(recall), K(class), A(area), M(maxDets)]
    recall = ev.eval["recall"]  # [T, K, A, M]

    def ap(iou_idx=None, area=0):
        p_ = precision[:, :, :, area, -1] if iou_idx is None else precision[iou_idx, :, :, area, -1]
        p_ = p_[p_ > -1]
        return float(p_.mean()) if p_.size else float("nan")

    def ar(area=0):
        r_ = recall[:, :, area, -1]
        r_ = r_[r_ > -1]
        return float(r_.mean()) if r_.size else float("nan")

    metrics = {
        "name": args.name or (Path(args.weights).stem + ("+sliced" if args.sliced else "")),
        "detector": detector.kind, "sliced": args.sliced, "tile": (args.tile or args.imgsz) if args.sliced else None,
        "weights": str(args.weights), "split": args.split, "images": len(images), "imgsz": args.imgsz,
        "max_det": args.max_det, "ms_per_image": 1000 * seconds / len(images),
        "mAP50_95": ap(), "mAP50": ap(0), "mAP75": ap(5),
        "AP_small": ap(area=1), "AP_medium": ap(area=2), "AP_large": ap(area=3),
        "AR": ar(), "AR_small": ar(1), "AR_medium": ar(2), "AR_large": ar(3),
    }

    # Per-class AP50 (area=all, maxDets=last).
    prec = precision[0, :, :, 0, -1]
    per_class = {}
    for k, cat_id in enumerate(ev.params.catIds):
        pk = prec[:, k]
        pk = pk[pk > -1]
        per_class[VISDRONE_NAMES[cat_id]] = float(pk.mean()) if pk.size else float("nan")
    metrics["AP50_per_class"] = per_class

    # Share of ground-truth boxes that are small, to put AP_small in context.
    areas = np.array([a["area"] for a in gt_dict["annotations"]])
    metrics["gt_boxes"] = int(areas.size)
    metrics["gt_share_small"] = float((areas < 32**2).mean()) if areas.size else 0.0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(f"\nmAP50={metrics['mAP50']:.3f}  mAP50-95={metrics['mAP50_95']:.3f}  "
          f"AP_small={metrics['AP_small']:.3f}  ({metrics['gt_share_small']:.0%} of boxes are small)  "
          f"{metrics['ms_per_image']:.0f} ms/image")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
