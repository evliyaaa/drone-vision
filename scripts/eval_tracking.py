"""Score tracking results against VisDrone-MOT ground truth (MOTA, IDF1, ID switches).

Follows the VisDrone MOT benchmark in scoring five classes (pedestrian, car, van, truck,
bus) and dropping ground truth marked as ignored (score 0). Matching is class-agnostic
at IoU >= 0.5. Numbers are comparable between your own runs, but not identical to the
official MATLAB toolkit, which also discards predictions inside ignored regions.

Example:
    python scripts/eval_tracking.py --gt-dir datasets/VisDrone-MOT/val/annotations \
        --pred-dir results/tracks/botsort --pred-dir results/tracks/bytetrack
"""

from __future__ import annotations

import argparse
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd

from common import MOT_EVAL_YOLO_CLASSES, iou_matrix, read_mot_file

EVAL_VISDRONE_IDS = [c + 1 for c in MOT_EVAL_YOLO_CLASSES]
METRICS = ["num_frames", "mota", "idf1", "idp", "idr", "precision", "recall",
           "num_switches", "num_false_positives", "num_misses", "mostly_tracked", "mostly_lost"]


def load_gt(path: Path) -> np.ndarray:
    gt = read_mot_file(path)
    if len(gt) == 0:
        return gt
    keep = (gt[:, 6] == 1) & np.isin(gt[:, 7], EVAL_VISDRONE_IDS)
    return gt[keep]


def load_pred(path: Path) -> np.ndarray:
    pr = read_mot_file(path)
    if len(pr) == 0:
        return pr
    return pr[np.isin(pr[:, 7], EVAL_VISDRONE_IDS)]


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
    p.add_argument("--out", default="results/tracking_metrics.csv")
    args = p.parse_args()

    mh = mm.metrics.create()
    rows = []
    for pred_dir in map(Path, args.pred_dir):
        accs, names = [], []
        for pred_file in sorted(pred_dir.glob("*.txt")):
            gt_file = Path(args.gt_dir) / pred_file.name
            if not gt_file.exists():
                print(f"skip {pred_file.name}: no ground truth")
                continue
            accs.append(evaluate_sequence(load_gt(gt_file), load_pred(pred_file), args.iou))
            names.append(pred_file.stem)
        if not accs:
            continue
        summary = mh.compute_many(accs, metrics=METRICS, names=names, generate_overall=True)
        summary.insert(0, "tracker", pred_dir.name)
        rows.append(summary.reset_index().rename(columns={"index": "sequence"}))
        print(f"\n== {pred_dir.name} ==")
        print(mm.io.render_summary(summary.drop(columns="tracker"), formatters=mh.formatters,
                                   namemap=mm.io.motchallenge_metric_names))

    if not rows:
        raise SystemExit("Nothing evaluated: check --gt-dir and --pred-dir.")
    df = pd.concat(rows, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    overall = df[df["sequence"] == "OVERALL"][["tracker", "mota", "idf1", "num_switches", "precision", "recall"]]
    print("\nOverall:\n" + overall.to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
