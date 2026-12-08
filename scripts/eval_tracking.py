"""Score tracking results against VisDrone-MOT ground truth (MOTA, IDF1, ID switches).

Follows the VisDrone MOT benchmark:
- scores five classes (pedestrian, car, van, truck, bus) and drops ground truth flagged as not
  considered (score 0);
- ignored regions: like `dropObjects.m` in the official toolkit (VisDrone2018-MOT-toolkit),
  boxes labelled "ignored region" (category 0) or "others" (category 11) form an ignore mask per
  frame, and any ground-truth object or prediction with >= 50 % of its area inside that mask is
  removed before matching. Without this, a detector that finds real but unannotated objects in
  those regions (e.g. a distant crowd) is charged with false positives.

Matching is class-agnostic at IoU >= 0.5 with motmetrics, while the official toolkit matches per
class, so numbers are comparable between runs here, but not identical to the MATLAB toolkit.

Example:
    python scripts/eval_tracking.py --gt-dir datasets/VisDrone-MOT/val/annotations \
        --pred-dir results/tracks/yolo26s_botsort --pred-dir results/tracks/yolo26s_bytetrack
    # previous behaviour (no ignored-region filtering):
    python scripts/eval_tracking.py ... --keep-ignored --out results/tracking_unfiltered.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd

from common import MOT_EVAL_YOLO_CLASSES, iou_matrix, read_mot_file

EVAL_VISDRONE_IDS = [c + 1 for c in MOT_EVAL_YOLO_CLASSES]
IGNORE_CATEGORIES = [0, 11]  # "ignored region" and "others", as in the official dropObjects.m
METRICS = ["num_frames", "mota", "idf1", "idp", "idr", "precision", "recall",
           "num_switches", "num_false_positives", "num_misses", "mostly_tracked", "mostly_lost"]


def drop_in_ignored(rows: np.ndarray, gt_all: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Remove rows (MOT format) with >= thr of their box area inside the frame's ignored regions.

    Port of dropObjects.m: the ignored boxes of a frame are rasterised into one mask (union, so
    overlapping regions are not double-counted), and each box's covered fraction is read from an
    integral image.
    """
    if len(rows) == 0 or len(gt_all) == 0:
        return rows
    ign_all = gt_all[np.isin(gt_all[:, 7], IGNORE_CATEGORIES)]
    if len(ign_all) == 0:
        return rows
    keep = np.ones(len(rows), dtype=bool)
    for f in np.unique(rows[:, 0]):
        ign = ign_all[ign_all[:, 0] == f]
        if len(ign) == 0:
            continue
        idx = np.flatnonzero(rows[:, 0] == f)
        boxes = np.round(rows[idx, 2:6]).astype(int)
        regions = np.maximum(0, np.round(ign[:, 2:6]).astype(int))
        h = int(max((regions[:, 1] + regions[:, 3]).max(), (boxes[:, 1] + boxes[:, 3]).max())) + 2
        w = int(max((regions[:, 0] + regions[:, 2]).max(), (boxes[:, 0] + boxes[:, 2]).max())) + 2
        mask = np.zeros((h, w), dtype=np.int32)
        for x, y, rw, rh in regions:
            mask[y : y + rh + 1, x : x + rw + 1] = 1  # inclusive end, as in the MATLAB code
        ii = np.zeros((h + 1, w + 1), dtype=np.int64)
        ii[1:, 1:] = mask.cumsum(0).cumsum(1)
        x1 = np.clip(boxes[:, 0], 0, w)
        y1 = np.clip(boxes[:, 1], 0, h)
        x2 = np.clip(boxes[:, 0] + boxes[:, 2], 0, w)
        y2 = np.clip(boxes[:, 1] + boxes[:, 3], 0, h)
        inside = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
        area = np.maximum(1, boxes[:, 2] * boxes[:, 3])
        keep[idx] = inside / area < thr
    return rows[keep]


def load_gt(path: Path, filter_ignored: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Returns (scored ground truth, all ground truth rows incl. ignored regions)."""
    gt_all = read_mot_file(path)
    if len(gt_all) == 0:
        return gt_all, gt_all
    gt = gt_all[(gt_all[:, 6] == 1) & np.isin(gt_all[:, 7], EVAL_VISDRONE_IDS)]
    if filter_ignored:
        gt = drop_in_ignored(gt, gt_all)
    return gt, gt_all


def load_pred(path: Path, gt_all: np.ndarray, filter_ignored: bool = True) -> np.ndarray:
    pr = read_mot_file(path)
    if len(pr) == 0:
        return pr
    pr = pr[np.isin(pr[:, 7], EVAL_VISDRONE_IDS)]
    return drop_in_ignored(pr, gt_all) if filter_ignored else pr


def evaluate_sequence(gt: np.ndarray, pred: np.ndarray, iou_thr: float = 0.5) -> mm.MOTAccumulator:
    acc = mm.MOTAccumulator(auto_id=False)
    frames = sorted(set(gt[:, 0].astype(int)) | set(pred[:, 0].astype(int))) if len(gt) or len(pred) else []
    for f in frames:
        g = gt[gt[:, 0] == f] if len(gt) else gt
        h = pred[pred[:, 0] == f] if len(pred) else pred
        iou = iou_matrix(g[:, 2:6], h[:, 2:6])
        dist = np.where(iou >= iou_thr, 1.0 - iou, np.nan)
        acc.update(g[:, 1].astype(int).tolist(), h[:, 1].astype(int).tolist(), dist, frameid=f)
    return acc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt-dir", required=True, help="Folder of <sequence>.txt VisDrone-MOT annotations")
    p.add_argument("--pred-dir", required=True, action="append", help="Folder of <sequence>.txt predictions (repeatable)")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--keep-ignored", action="store_true",
                   help="Do not remove boxes inside ignored regions (the behaviour before this option existed)")
    p.add_argument("--out", default="results/tracking_metrics.csv")
    args = p.parse_args()
    filt = not args.keep_ignored
    print(f"Ignored-region filtering: {'on (as in the official toolkit)' if filt else 'off'}")

    mh = mm.metrics.create()
    rows, dropped = [], {}
    for pred_dir in map(Path, args.pred_dir):
        accs, names, n_before, n_after = [], [], 0, 0
        for pred_file in sorted(pred_dir.glob("*.txt")):
            gt_file = Path(args.gt_dir) / pred_file.name
            if not gt_file.exists():
                print(f"skip {pred_file.name}: no ground truth")
                continue
            gt, gt_all = load_gt(gt_file, filt)
            pred = load_pred(pred_file, gt_all, filt)
            n_before += len(load_pred(pred_file, gt_all, False))
            n_after += len(pred)
            accs.append(evaluate_sequence(gt, pred, args.iou))
            names.append(pred_file.stem)
        if not accs:
            continue
        dropped[pred_dir.name] = 1 - n_after / max(1, n_before)
        summary = mh.compute_many(accs, metrics=METRICS, names=names, generate_overall=True)
        summary.insert(0, "tracker", pred_dir.name)
        summary["ignored_filter"] = filt
        rows.append(summary.reset_index().rename(columns={"index": "sequence"}))
        print(f"\n== {pred_dir.name} ==  ({dropped[pred_dir.name]:.1%} of predicted boxes were inside ignored regions)")
        print(mm.io.render_summary(summary.drop(columns=["tracker", "ignored_filter"]), formatters=mh.formatters,
                                   namemap=mm.io.motchallenge_metric_names))

    if not rows:
        raise SystemExit("Nothing evaluated: check --gt-dir and --pred-dir.")
    df = pd.concat(rows, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    overall = df[df["sequence"] == "OVERALL"][["tracker", "mota", "idf1", "num_switches", "precision", "recall"]].copy()
    overall["boxes_in_ignored"] = overall["tracker"].map(dropped).map("{:.1%}".format)
    print("\nOverall:\n" + overall.to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
