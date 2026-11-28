"""Fine-tune a YOLO26 detector on VisDrone2019-DET.

Example (Kaggle T4):
    python scripts/train.py --model yolo26s.pt --epochs 50 --imgsz 640 --batch 16

The dataset (~2 GB) downloads and converts automatically on the first run.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def training_finished(last: Path) -> bool:
    """Ultralytics strips the optimizer and sets epoch=-1 in last.pt when a run completes (or early-stops)."""
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    return ckpt.get("epoch", -1) == -1 or ckpt.get("optimizer") is None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo26s.pt", help="Pretrained weights to start from")
    p.add_argument("--data", default="VisDrone.yaml", help="Dataset YAML (built into Ultralytics)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="'0' for one GPU, '0,1' for two, 'cpu' for CPU")
    p.add_argument("--patience", type=int, default=15, help="Early-stop after N epochs without improvement")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--name", default="visdrone_yolo26s")
    p.add_argument("--fraction", type=float, default=1.0, help="Use a fraction of the train set (for quick tests)")
    p.add_argument("--resume", action="store_true",
                   help="Continue from <project>/<name>/weights/last.pt if it exists (e.g. after a Colab disconnect)")
    args = p.parse_args()
    # Ultralytics 8.4 nests a *relative* project under its runs_dir/<task>/; absolute keeps the path predictable.
    args.project = str(Path(args.project).resolve())

    last = Path(args.project) / args.name / "weights" / "last.pt"
    if args.resume and last.exists() and training_finished(last):
        print(f"Training already finished ({last}); nothing to resume. Best weights: {last.with_name('best.pt')}")
        return
    if args.resume and last.exists():
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)  # restores every training argument, the epoch and the optimizer from last.pt
        print(f"\nBest weights: {model.trainer.best}")
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        workers=args.workers,
        project=args.project,
        name=args.name,
        fraction=args.fraction,
        seed=0,
        deterministic=True,
        plots=True,
        exist_ok=True,
    )
    print(f"\nBest weights: {model.trainer.best}")


if __name__ == "__main__":
    main()
