"""Fine-tune RF-DETR (Roboflow, COCO-pretrained, DINOv2 backbone) on VisDrone2019-DET.

Reuses the VisDrone copy that Ultralytics downloads and converts (images/<split>, labels/<split>):
the script only builds the YOLO layout RF-DETR expects (data.yaml + train/valid/test with
images/ and labels/) out of symlinks, so nothing is copied or converted twice.

Example (Kaggle T4):
    pip install -r requirements-rfdetr.txt
    python scripts/train_rfdetr.py --data-dir /tmp/datasets/VisDrone --download \
        --size small --resolution 640 --epochs 20 --output-dir runs/rfdetr

Quick smoke test (5 % of train, 1 epoch) before the long run:
    python scripts/train_rfdetr.py --data-dir /tmp/datasets/VisDrone --fraction 0.05 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from common import VISDRONE_NAMES
from detectors import RFDETR_CLASSES

IMG_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = {"train": "train", "valid": "val", "test": "test"}  # RF-DETR name -> Ultralytics name


def link(src: Path, dst: Path) -> None:
    """Symlink, or copy where symlinks are not allowed (e.g. Windows without developer mode)."""
    try:
        os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())
    except OSError:
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)


def build_layout(data_dir: Path, out: Path, fraction: float = 1.0) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for rf_split, ul_split in SPLITS.items():
        img_src, lbl_src = data_dir / "images" / ul_split, data_dir / "labels" / ul_split
        if not img_src.exists():
            if rf_split == "test":
                continue
            raise SystemExit(f"Missing {img_src}. Run with --download, or check --data-dir.")
        (out / rf_split).mkdir()
        if fraction >= 1.0 or rf_split != "train":
            link(img_src, out / rf_split / "images")
            link(lbl_src, out / rf_split / "labels")
        else:
            imgs = sorted(p for p in img_src.iterdir() if p.suffix.lower() in IMG_EXTS)
            imgs = imgs[: max(1, int(len(imgs) * fraction))]
            (out / rf_split / "images").mkdir()
            (out / rf_split / "labels").mkdir()
            for im in imgs:
                link(im, out / rf_split / "images" / im.name)
                lbl = lbl_src / f"{im.stem}.txt"
                if lbl.exists():
                    link(lbl, out / rf_split / "labels" / lbl.name)
    yaml_lines = [f"path: {out.resolve().as_posix()}", "train: train/images", "val: valid/images"]
    if (out / "test").exists():
        yaml_lines.append("test: test/images")
    yaml_lines += [f"nc: {len(VISDRONE_NAMES)}", "names: [" + ", ".join(f"'{n}'" for n in VISDRONE_NAMES) + "]"]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    return out


def supported_train_kwargs(kwargs: dict) -> dict:
    """Drop arguments this rfdetr version doesn't know, instead of crashing a 5-hour run at the start."""
    try:
        from rfdetr.config import TrainConfig

        fields = set(getattr(TrainConfig, "model_fields", {}) or getattr(TrainConfig, "__fields__", {}))
    except Exception:  # noqa: BLE001
        return kwargs
    if not fields:
        return kwargs
    dropped = sorted(set(kwargs) - fields)
    if dropped:
        print(f"Note: this rfdetr version has no {dropped}; skipping them.")
    return {k: v for k, v in kwargs.items() if k in fields}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="datasets/VisDrone", help="Ultralytics VisDrone root (images/, labels/)")
    p.add_argument("--download", action="store_true", help="Download VisDrone via Ultralytics if it's missing")
    p.add_argument("--layout-dir", default=None, help="Where to build the RF-DETR layout (default: <data-dir>_rfdetr)")
    p.add_argument("--size", default="small", choices=list(RFDETR_CLASSES))
    p.add_argument("--resolution", type=int, default=640, help="Multiple of 32; 640 matches the YOLO26 baseline")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", default="4", help="Integer, or 'auto' to let RF-DETR probe GPU memory")
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch-size x grad-accum")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5, help="Early stop after N epochs without val mAP gain")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fraction", type=float, default=1.0, help="Use a fraction of the train set (smoke test)")
    p.add_argument("--output-dir", default="runs/rfdetr")
    p.add_argument("--resume", action="store_true",
                   help="Continue from <output-dir>/last.ckpt if it exists (written after every epoch)")
    p.add_argument("--checkpoint-interval", type=int, default=10,
                   help="Extra checkpoint_<epoch>.ckpt every N epochs; raise it to save Drive space")
    p.add_argument("--weights-out", default="weights/rfdetr_best.pth")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    if args.download and not (data_dir / "images" / "train").exists():
        from ultralytics.data.utils import check_det_dataset

        check_det_dataset("VisDrone.yaml")  # downloads + converts into the Ultralytics datasets_dir
    layout = build_layout(data_dir, Path(args.layout_dir or f"{data_dir}_rfdetr"), args.fraction)
    print(f"RF-DETR dataset: {layout}")

    import rfdetr

    model = getattr(rfdetr, RFDETR_CLASSES[args.size])(resolution=args.resolution)
    batch = args.batch_size if args.batch_size == "auto" else int(args.batch_size)
    train_kwargs = supported_train_kwargs({
        "dataset_dir": str(layout), "output_dir": args.output_dir, "epochs": args.epochs,
        "batch_size": batch, "grad_accum_steps": args.grad_accum, "lr": args.lr,
        "early_stopping": True, "early_stopping_patience": args.patience,
        "eval_max_dets": 500,  # VisDrone images are crowded; same cap as the official toolkit
        "num_workers": args.workers, "seed": 0, "class_names": VISDRONE_NAMES,
        "checkpoint_interval": args.checkpoint_interval,
    })
    last = Path(args.output_dir) / "last.ckpt"
    if args.resume and last.exists():
        print(f"Resuming from {last}")
        train_kwargs["resume"] = str(last)
    model.train(**train_kwargs)

    out_dir = Path(args.output_dir)
    best = next((out_dir / f for f in ["checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                                       "checkpoint_best_regular.pth"] if (out_dir / f).exists()), None)
    if best is None:
        raise SystemExit(f"No best checkpoint in {out_dir}")
    Path(args.weights_out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.weights_out)
    meta = {"size": args.size, "resolution": args.resolution, "epochs": args.epochs, "source": best.name}
    Path(args.weights_out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"\nBest weights: {best} -> {args.weights_out}")


if __name__ == "__main__":
    main()
