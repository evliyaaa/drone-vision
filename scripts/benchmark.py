"""Measure CPU latency of PyTorch vs exported models on real images: the 'edge' numbers.

Run it on a laptop CPU, which is a fair stand-in for an onboard computer without a GPU.

Examples:
    python scripts/benchmark.py --models best.pt best.onnx --images datasets/VisDrone/images/val --n 100
    python scripts/benchmark.py --models best.pt rfdetr_best.pth --sliced --images ... --n 30 --out results/benchmark_sliced.csv

YOLO models use Ultralytics' own pre/inference/post timings. RF-DETR checkpoints and sliced
inference are timed end to end with a wall clock (inference column = end-to-end).
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from detectors import detector_kind, load_detector  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def size_mb(path: Path) -> float:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6


def cpu_name() -> str:
    try:
        import cpuinfo  # optional: pip install py-cpuinfo
        return cpuinfo.get_cpu_info().get("brand_raw", platform.processor())
    except Exception:
        return platform.processor() or platform.machine()


def wall_clock(m: str, imgs: list, args) -> dict:
    """End-to-end time per image for detectors without Ultralytics' speed breakdown."""
    import cv2

    det = load_detector(m, imgsz=args.imgsz, conf=0.25, device=args.device, sliced=args.sliced)
    frames = [cv2.imread(im) if isinstance(im, str) else im for im in imgs]
    for f in frames[: args.warmup]:
        det.predict([f])
    times = []
    for f in frames:
        t0 = time.perf_counter()
        det.predict([f])
        times.append(1000 * (time.perf_counter() - t0))
    t = np.array(times)
    row = {
        "model": Path(m).name + ("+sliced" if args.sliced else ""), "format": Path(m).suffix.lstrip("."),
        "size_MB": round(size_mb(Path(m)), 1), "imgsz": args.imgsz, "images": len(frames),
        "inference_ms_mean": round(float(t.mean()), 1), "inference_ms_p90": round(float(np.percentile(t, 90)), 1),
        "total_ms_mean": round(float(t.mean()), 1), "FPS": round(1000 / float(t.mean()), 1),
        "device": args.device, "cpu": cpu_name(),
    }
    print(f"{row['model']:>28}: {row['total_ms_mean']:7.1f} ms end-to-end, {row['FPS']:5.1f} FPS")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help=".pt, .onnx or *_openvino_model paths")
    p.add_argument("--images", default=None, help="Folder of test images (random noise if omitted)")
    p.add_argument("--n", type=int, default=100, help="Images to time per model")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--sliced", action="store_true", help="Time sliced inference (tiles + full frame) instead")
    p.add_argument("--out", default="results/benchmark.csv")
    args = p.parse_args()

    if args.images:
        imgs = sorted(str(f) for f in Path(args.images).iterdir() if f.suffix.lower() in IMG_EXTS)[: args.n]
    else:
        rng = np.random.default_rng(0)
        imgs = [rng.integers(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8) for _ in range(args.n)]
    if not imgs:
        raise SystemExit("No images found.")

    rows = []
    for m in args.models:
        if args.sliced or detector_kind(m) == "rfdetr":
            rows.append(wall_clock(m, imgs, args))
            continue
        model = YOLO(m, task="detect")
        for im in imgs[: args.warmup]:
            model.predict(im, imgsz=args.imgsz, device=args.device, verbose=False)
        pre, inf, post = [], [], []
        for im in imgs:
            s = model.predict(im, imgsz=args.imgsz, device=args.device, verbose=False)[0].speed
            pre.append(s["preprocess"]); inf.append(s["inference"]); post.append(s["postprocess"])
        total = np.array(pre) + np.array(inf) + np.array(post)
        rows.append({
            "model": Path(m).name, "format": Path(m).suffix.lstrip(".") or "openvino",
            "size_MB": round(size_mb(Path(m)), 1), "imgsz": args.imgsz, "images": len(imgs),
            "inference_ms_mean": round(float(np.mean(inf)), 1), "inference_ms_p90": round(float(np.percentile(inf, 90)), 1),
            "total_ms_mean": round(float(total.mean()), 1), "FPS": round(1000 / float(total.mean()), 1),
            "device": args.device, "cpu": cpu_name(),
        })
        print(f"{rows[-1]['model']:>28}: {rows[-1]['inference_ms_mean']:7.1f} ms inference, "
              f"{rows[-1]['FPS']:5.1f} FPS end-to-end")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    # Markdown table ready to paste into the README
    cols = ["model", "size_MB", "inference_ms_mean", "total_ms_mean", "FPS"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for _, r in df[cols].iterrows():
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\nCPU: {rows[0]['cpu']}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
