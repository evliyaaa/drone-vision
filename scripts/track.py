"""Track objects through a drone video (or a folder of frames) and save an annotated video
plus a MOT-format results file.

Detector and tracker are independent: any detector from detectors.py (YOLO26, RF-DETR,
either with sliced inference) feeds the same Ultralytics trackers, so a tracking
comparison measures the detector, not a different tracking implementation.

Trackers (all from Ultralytics >= 8.4.63):
  bytetrack  - motion + IoU association, no camera-motion compensation
  botsort    - adds global motion compensation (sparse optical flow), which helps
               when the drone itself moves
  tracktrack - Ultralytics' default since 8.4 (Shim et al., CVPR 2025): track-perspective
               association with a multi-cue cost (HMIoU, confidence, corner angle), iterative
               assignment, track-aware initialisation, plus the same camera-motion compensation

Examples:
    python scripts/track.py --weights weights/best.pt \
        --source datasets/VisDrone-MOT/val/sequences/uav0000086_00000_v --tracker botsort
    python scripts/track.py --weights weights/rfdetr_best.pth --sliced --tag rfdetr-sliced \
        --source datasets/VisDrone-MOT/val/sequences/uav0000086_00000_v --tracker botsort
Outputs go to <out-dir>/<tag>_<tracker>/ (or <out-dir>/<tracker>/ without --tag).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from common import IMG_EXTS, MOT_EVAL_YOLO_CLASSES, VISDRONE_NAMES, iter_frames
from detectors import Dets, load_detector


def color_for(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def draw(frame: np.ndarray, boxes, ids, classes, trails, show_trails: bool) -> np.ndarray:
    out = frame.copy()
    lw = max(1, round(min(frame.shape[:2]) / 600))
    for (x1, y1, x2, y2), tid, c in zip(boxes, ids, classes):
        col = color_for(tid)
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, lw)
        label = f"{tid} {VISDRONE_NAMES[c] if c < len(VISDRONE_NAMES) else c}"
        cv2.putText(out, label, (int(x1), max(10, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35 * lw + 0.1, col, lw, cv2.LINE_AA)
        if show_trails and len(trails[tid]) > 1:
            # Skip segments with a big jump (an ID handed to another object) so the demo stays readable.
            max_jump = 0.05 * frame.shape[1]
            pts = list(trails[tid])
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                if abs(bx - ax) + abs(by - ay) < max_jump:
                    cv2.line(out, (int(ax), int(ay)), (int(bx), int(by)), col, lw, cv2.LINE_AA)
    return out


TRACKERS = ["bytetrack", "botsort", "tracktrack"]  # compared in the README; any Ultralytics tracker name works


def make_tracker(name: str, device=None):
    """Build an Ultralytics tracker (bytetrack, botsort, tracktrack, ...) from its default YAML, as model.track() does."""
    import inspect

    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    args = IterableSimpleNamespace(**YAML.load(check_yaml(name if name.endswith(".yaml") else f"{name}.yaml")))
    args.device = device  # only used by trackers with a ReID encoder (off by default)
    if args.tracker_type not in TRACKER_MAP:
        raise SystemExit(f"Tracker '{args.tracker_type}' not in this Ultralytics version ({sorted(TRACKER_MAP)}); "
                         "TrackTrack needs ultralytics>=8.4.63.")
    cls = TRACKER_MAP[args.tracker_type]
    # 8.4 trackers take only `args`; older ones also took frame_rate (Ultralytics always passed 30).
    tracker = cls(args=args, frame_rate=30) if "frame_rate" in inspect.signature(cls).parameters else cls(args=args)
    if hasattr(tracker, "reset_id"):
        tracker.reset_id()  # IDs start at 1 for every sequence
    return tracker


def update_tracker(tracker, dets: Dets, frame: np.ndarray) -> np.ndarray:
    """Feed one frame of detections; returns (M, 8) [x1, y1, x2, y2, id, score, cls, det_idx].

    Like Ultralytics 8.4, the tracker is updated on every frame, including frames without detections, so lost
    tracks age correctly. TrackTrack's optional `dets_del` input (boxes recovered from a looser NMS inside the
    Ultralytics predictor) is not passed: detections here come from our own detector wrappers. Ultralytics skips
    it too for detectors without NMS.
    """
    from ultralytics.engine.results import Boxes

    data = np.concatenate([dets.xyxy, dets.conf[:, None], dets.cls[:, None].astype(np.float32)], axis=1)
    tracks = tracker.update(Boxes(data.astype(np.float32), frame.shape[:2]).cpu().numpy(), frame)
    return np.asarray(tracks, dtype=np.float64).reshape(-1, 8) if len(tracks) else np.zeros((0, 8))


def track_sequence(weights: str, source: str | Path, tracker: str = "botsort", out_dir: str | Path = "results/tracks",
                   imgsz: int = 640, conf: float = 0.1, device: str | None = None, classes: list[int] | None = None,
                   fps: float = 25.0, max_frames: int | None = None, save_video: bool = True,
                   show_trails: bool = True, name: str | None = None, sliced: bool = False,
                   tile: int | None = None, overlap: float = 0.2, tag: str | None = None, detector=None,
                   det_cache: str | Path | None = None, skip_existing: bool = False) -> dict:
    """Track one sequence. The tracker is new per call, so its state never leaks between sequences.

    detector:      a loaded detector (from load_detector) to reuse across sequences.
    det_cache:     folder for per-sequence detections (.npz). Running several trackers over the same detector
                   then costs one detection pass; the cached detection time still counts in the reported FPS.
    skip_existing: return the saved stats if this sequence was already tracked (resume after a disconnect).
    """
    source = Path(source)
    name = name or source.stem
    run = f"{tag}_{tracker}" if tag else tracker
    out_dir = Path(out_dir) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path, video_path, stats_path = out_dir / f"{name}.txt", out_dir / f"{name}.mp4", out_dir / f"{name}.json"
    if skip_existing and txt_path.exists() and stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if not save_video or (stats.get("video") and Path(stats["video"]).exists()):
            print(f"[{run}] {name}: already done, skipping")
            return stats

    cache = DetCache(Path(det_cache) / f"{name}.npz" if det_cache else None)
    if detector is None and not cache.complete(source, max_frames):
        detector = load_detector(weights, imgsz=imgsz, conf=conf, device=device, sliced=sliced, tile=tile,
                                 overlap=overlap)
    trk = make_tracker(tracker, device)
    keep_cls = np.asarray(classes) if classes is not None else None
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
    writer, lines, times, n_frames = None, [], [], 0

    for frame_no, frame in iter_frames(source, max_frames):
        t0 = time.perf_counter()
        dets, det_seconds = cache.get(frame_no)
        if dets is None:
            dets = detector.predict([frame])[0]
            det_seconds = time.perf_counter() - t0
            cache.put(frame_no, dets, det_seconds)
            t0 = time.perf_counter()
        dets = dets.take(dets.conf >= conf)
        if keep_cls is not None:
            dets = dets.take(np.isin(dets.cls, keep_cls))
        tracks = update_tracker(trk, dets, frame)
        times.append(det_seconds + time.perf_counter() - t0)
        n_frames += 1

        boxes, ids, cls_ = tracks[:, :4], tracks[:, 4].astype(int).tolist(), tracks[:, 6].astype(int).tolist()
        for (x1, y1, x2, y2), tid, c, s in zip(boxes, ids, cls_, tracks[:, 5]):
            # MOT format: frame,id,x,y,w,h,score,class(VisDrone id),-1,-1
            lines.append(f"{frame_no},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{s:.3f},{c + 1},-1,-1")
            trails[tid].append(((x1 + x2) / 2, (y1 + y2) / 2))

        if save_video:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            vis = draw(frame, boxes, ids, cls_, trails, show_trails)
            ms = 1000 * float(np.mean(times[-30:]))
            cv2.putText(vis, f"{run} | {1000 / ms:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(vis)

    if writer is not None:
        writer.release()
    cache.save()
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    unique_ids = len({int(l.split(",")[1]) for l in lines})
    stats = {"sequence": name, "tracker": tracker, "run": run,
             "detector": detector.kind if detector is not None else cache.kind, "frames": n_frames,
             "tracks": unique_ids, "fps": n_frames / sum(times) if times else 0.0, "txt": str(txt_path),
             "video": str(video_path) if save_video else None}
    stats_path.write_text(json.dumps(stats, indent=2))  # written last: marks the sequence as done
    print(f"[{run}] {name}: {n_frames} frames, {unique_ids} track IDs, {stats['fps']:.1f} FPS -> {txt_path}")
    return stats


class DetCache:
    """Per-sequence detection cache: frame -> (Dets, detection seconds), stored as one .npz."""

    def __init__(self, path: Path | None):
        self.path, self.frames, self.dirty, self.kind = path, {}, False, "cached"
        if path is not None and path.exists():
            z = np.load(path)
            frame_ids, starts, secs = z["frame"], z["start"], z["seconds"]
            for i, f in enumerate(frame_ids):
                a, b = starts[i], starts[i + 1]
                self.frames[int(f)] = (Dets(z["xyxy"][a:b], z["conf"][a:b], z["cls"][a:b]), float(secs[i]))

    def complete(self, source: Path, max_frames: int | None) -> bool:
        if not self.frames:
            return False
        n = len([p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS]) if source.is_dir() else None
        if n is None:
            return False
        n = min(n, max_frames) if max_frames else n
        return all(i in self.frames for i in range(1, n + 1))

    def get(self, frame_no: int):
        return self.frames.get(frame_no, (None, 0.0))

    def put(self, frame_no: int, dets: Dets, seconds: float) -> None:
        if self.path is not None:
            self.frames[frame_no], self.dirty = (dets, seconds), True

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        ids = sorted(self.frames)
        items = [self.frames[i] for i in ids]
        starts = np.cumsum([0] + [len(d) for d, _ in items])
        all_d = Dets.concat([d for d, _ in items])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, frame=np.array(ids), start=starts, seconds=np.array([s for _, s in items]),
                            xyxy=all_d.xyxy, conf=all_d.conf, cls=all_d.cls)
        tmp.replace(self.path)  # atomic, so a disconnect never leaves a half-written cache


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="YOLO .pt/.onnx or RF-DETR .pth")
    p.add_argument("--source", required=True, help="Video file or folder of frames")
    p.add_argument("--tracker", default="botsort", help=f"{', '.join(TRACKERS)} (or any Ultralytics tracker YAML)")
    p.add_argument("--det-cache", default=None,
                   help="Folder to cache detections in; use one folder per detector + threshold")
    p.add_argument("--skip-existing", action="store_true", help="Skip a sequence that is already tracked")
    p.add_argument("--out-dir", default="results/tracks")
    p.add_argument("--tag", default=None, help="Detector label for the output folder, e.g. rfdetr-sliced")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.1, help="Low, so the tracker also sees weak detections")
    p.add_argument("--sliced", action="store_true", help="Sliced inference (tiles + full frame)")
    p.add_argument("--tile", type=int, default=None)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--device", default=None)
    p.add_argument("--fps", type=float, default=25.0, help="FPS of the output video")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--all-classes", action="store_true",
                   help="Track all 10 classes (default: the 5 classes the VisDrone MOT benchmark scores)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--no-trails", action="store_true")
    args = p.parse_args()

    track_sequence(args.weights, args.source, args.tracker, args.out_dir, args.imgsz, args.conf, args.device,
                   None if args.all_classes else MOT_EVAL_YOLO_CLASSES, args.fps, args.max_frames,
                   not args.no_video, not args.no_trails, sliced=args.sliced, tile=args.tile,
                   overlap=args.overlap, tag=args.tag, det_cache=args.det_cache, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
