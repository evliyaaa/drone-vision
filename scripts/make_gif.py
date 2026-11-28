"""Turn a tracking video into a small GIF for the README.

Example:
    python scripts/make_gif.py --video results/tracks/botsort/uav0000086_00000_v.mp4 \
        --out assets/demo.gif --start 2 --seconds 8 --width 720
"""

import argparse
from pathlib import Path

import cv2
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="assets/demo.gif")
    p.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p.add_argument("--seconds", type=float, default=8.0, help="GIF length in seconds")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--colors", type=int, default=96, help="Palette size; fewer colours = smaller file")
    p.add_argument("--gif-fps", type=float, default=10.0, help="Frames per second in the GIF (keeps the file small)")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / args.gif_fps))
    first, last = int(args.start * fps), int((args.start + args.seconds) * fps)

    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or i > last:
            break
        if i >= first and (i - first) % step == 0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (args.width, round(h * args.width / w)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        i += 1
    cap.release()
    if not frames:
        raise SystemExit("No frames in the selected time range.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=args.colors) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / args.gif_fps), loop=0, optimize=True)
    print(f"Saved {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
