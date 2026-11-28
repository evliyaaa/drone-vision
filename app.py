"""Gradio demo: upload a drone image or short video and see detections / tracks.

Run locally:      python app.py --weights weights/best.pt
Hugging Face:     create a Gradio Space, add this file, requirements.txt, scripts/ and weights/best.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from track import track_sequence  # noqa: E402

WEIGHTS = os.environ.get("WEIGHTS", "weights/best.pt")
MAX_VIDEO_FRAMES = 300  # keep CPU demos short


def detect_image(image, conf: float):
    model = YOLO(WEIGHTS)
    r = model.predict(image[:, :, ::-1], conf=conf, verbose=False)[0]  # Gradio gives RGB; YOLO expects BGR
    counts = {}
    for c in r.boxes.cls.int().tolist():
        counts[r.names[c]] = counts.get(r.names[c], 0) + 1
    summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items(), key=lambda x: -x[1])) or "nothing detected"
    return r.plot()[:, :, ::-1], f"{len(r.boxes)} objects: {summary} | {r.speed['inference']:.0f} ms inference"


def track_video(video_path: str, tracker: str):
    out_dir = Path(tempfile.mkdtemp())
    fps = cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS) or 25.0
    stats = track_sequence(WEIGHTS, video_path, tracker=tracker, out_dir=out_dir, fps=fps,
                           max_frames=MAX_VIDEO_FRAMES, classes=None)
    # Re-encode to H.264 if ffmpeg is available so browsers can play it
    src = Path(stats["video"])
    h264 = src.with_name(src.stem + "_h264.mp4")
    if os.system(f'ffmpeg -y -loglevel error -i "{src}" -c:v libx264 -preset veryfast -pix_fmt yuv420p "{h264}"') == 0:
        src = h264
    return str(src), f"{stats['frames']} frames, {stats['tracks']} track IDs, {stats['fps']:.1f} FPS on this machine"


with gr.Blocks(title="Drone Vision Pipeline") as demo:
    gr.Markdown("# Drone Vision Pipeline\nYOLO26 fine-tuned on VisDrone: small-object detection and multi-object "
                "tracking from aerial video. Runs on CPU.")
    with gr.Tab("Image"):
        with gr.Row():
            img_in = gr.Image(label="Drone image")
            img_out = gr.Image(label="Detections")
        conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
        img_txt = gr.Textbox(label="Summary")
        gr.Button("Detect").click(detect_image, [img_in, conf], [img_out, img_txt])
    with gr.Tab("Video tracking"):
        with gr.Row():
            vid_in = gr.Video(label=f"Drone video (first {MAX_VIDEO_FRAMES} frames are used)")
            vid_out = gr.Video(label="Tracks")
        tracker = gr.Radio(["botsort", "bytetrack", "tracktrack"], value="botsort", label="Tracker")
        vid_txt = gr.Textbox(label="Summary")
        gr.Button("Track").click(track_video, [vid_in, tracker], [vid_out, vid_txt])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    WEIGHTS = a.weights
    demo.launch(share=a.share)
