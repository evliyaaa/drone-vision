"""Turn detection / tracking result files into the Markdown tables used in the README.

Example:
    python scripts/compare.py --detection results/detection_*.json --tracking results/tracking_metrics.csv
Writes results/comparison.md and prints it.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def detection_table(files: list[str]) -> str:
    rows = [json.loads(Path(f).read_text()) for f in files]
    rows.sort(key=lambda r: (r.get("detector", ""), r.get("sliced", False)))
    out = ["| Model | mAP50 | mAP50-95 | AP small | AP medium | AP large | AR small | ms / image (GPU) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ms = f"{r['ms_per_image']:.0f}" if "ms_per_image" in r else "-"
        out.append(f"| {r.get('name', r['weights'])} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {r['AP_small']:.3f} | "
                   f"{r['AP_medium']:.3f} | {r['AP_large']:.3f} | {r['AR_small']:.3f} | {ms} |")
    names = sorted({n for r in rows for n in r["AP50_per_class"]}, key=lambda n: list(rows[0]["AP50_per_class"]).index(n))
    out += ["", "AP50 per class:", "", "| Model | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for r in rows:
        out.append(f"| {r.get('name', r['weights'])} | " + " | ".join(f"{r['AP50_per_class'][n]:.2f}" for n in names) + " |")
    return "\n".join(out)


TRACKER_ORDER = ["bytetrack", "botsort", "tracktrack"]


def split_run(run: str) -> tuple[str, str]:
    """'rfdetr-sliced_botsort' -> ('rfdetr-sliced', 'botsort'); a bare 'botsort' is the untagged YOLO baseline."""
    det, _, trk = run.rpartition("_")
    return (det or "yolo26s"), trk


def tracking_tables(csvs: list[str]) -> str:
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    df = df[df["sequence"] == "OVERALL"].drop_duplicates("tracker", keep="last")
    df[["detector", "trk"]] = df["tracker"].apply(lambda r: pd.Series(split_run(r)))

    # Compact matrix: detector rows x tracker columns, each cell "MOTA / IDF1 / ID switches".
    trackers = [t for t in TRACKER_ORDER if t in set(df["trk"])] + sorted(set(df["trk"]) - set(TRACKER_ORDER))
    out = ["MOTA / IDF1 / ID switches (OVERALL row of each run):", "",
           "| Detector | " + " | ".join(trackers) + " |", "|---" * (len(trackers) + 1) + "|"]
    for det in dict.fromkeys(df["detector"]):
        cells = []
        for t in trackers:
            r = df[(df["detector"] == det) & (df["trk"] == t)]
            cells.append("-" if r.empty else
                         f"{100 * r['mota'].iloc[0]:.1f} / {100 * r['idf1'].iloc[0]:.1f} / {int(r['num_switches'].iloc[0])}")
        out.append(f"| {det} | " + " | ".join(cells) + " |")

    out += ["", "| Detector + tracker | MOTA | IDF1 | ID switches | Precision | Recall |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        out.append(f"| {r['tracker']} | {100 * r['mota']:.1f} | {100 * r['idf1']:.1f} | {int(r['num_switches'])} | "
                   f"{100 * r['precision']:.1f} | {100 * r['recall']:.1f} |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detection", nargs="*", default=["results/detection_*.json"], help="JSON files or globs")
    p.add_argument("--tracking", nargs="*", default=["results/tracking_metrics*.csv"])
    p.add_argument("--out", default="results/comparison.md")
    args = p.parse_args()

    det_files = sorted({f for g in args.detection for f in glob.glob(g)})
    trk_files = sorted({f for g in args.tracking for f in glob.glob(g)})
    parts = []
    if det_files:
        parts += ["### Detection", "", detection_table(det_files), ""]
    if trk_files:
        parts += ["### Tracking", "", tracking_tables(trk_files), ""]
    if not parts:
        raise SystemExit("No result files found.")
    text = "\n".join(parts)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
