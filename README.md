# Drone Vision Pipeline: small-object detection and tracking from aerial video

<!-- Replace with your GIF after the Colab / Kaggle run: assets/demo.gif -->
![Demo: YOLO26 + BoT-SORT tracking on VisDrone](assets/demo.gif)

An end-to-end computer vision pipeline for drone footage: **detect** tiny objects, **track** them while the camera moves, and **run on a CPU** like an onboard computer. Built on public data (VisDrone2019) for dual-use applications such as traffic monitoring, search and rescue and infrastructure inspection.

| | |
|---|---|
| Detectors | **YOLO26s** (CNN, baseline) vs **RF-DETR-S** (transformer, DINOv2 backbone), both fine-tuned on VisDrone2019-DET (10 classes) |
| Small objects | Sliced inference (SAHI-style tiles + full frame, merged by NMS) for either detector |
| Trackers | ByteTrack vs BoT-SORT (camera-motion compensation) vs TrackTrack (Ultralytics' default since 8.4), fed by any detector |
| Evaluation | COCO mAP incl. small / medium / large objects; MOTA, IDF1, ID switches; all detectors scored by the same code |
| Deployment | ONNX export, CPU latency benchmark (incl. the cost of slicing) |
| Demo | Gradio app (image + video) |

```mermaid
flowchart LR
    A[Drone video] --> S{Sliced<br/>inference?}
    S -->|full frame| B
    S -->|tiles + full frame, NMS| B
    B[Detector<br/>YOLO26s or RF-DETR-S] --> C{Tracker}
    C -->|ByteTrack| D[Tracks + IDs]
    C -->|BoT-SORT + motion compensation| D
    C -->|TrackTrack| D
    D --> E[Annotated video / MOT file]
    B --> F[ONNX export] --> G[CPU benchmark]
```

## Results

> Fill these in from `results/comparison.md` (written by `scripts/compare.py`) after the Colab or Kaggle runs. Keep the numbers honest: small objects are the hard part, and showing that is the point.

### Detection: VisDrone2019-DET val (548 images, 640 px)

| Model | mAP50 | mAP50-95 | AP small | AP medium | AP large | ms / image (T4) |
|---|---|---|---|---|---|---|
| YOLO26s | TBD | TBD | TBD | TBD | TBD | TBD |
| YOLO26s + sliced inference | TBD | TBD | TBD | TBD | TBD | TBD |
| RF-DETR-S | TBD | TBD | TBD | TBD | TBD | TBD |
| RF-DETR-S + sliced inference | TBD | TBD | TBD | TBD | TBD | TBD |

About **69 %** of ground-truth boxes in VisDrone val are *small* (< 32 x 32 px), so **AP small** is the column to read.

- Same data, same 640 px input, same COCO evaluation code (up to 500 detections per image) for every row. `scripts/compare.py` builds this table and the per-class AP50 table from `results/detection_*.json`.
- Sliced inference: overlapping 640 px tiles (20 % overlap) at full resolution, plus the downscaled full frame. Boxes cut by an inner tile edge are dropped, and the rest are merged with class-wise NMS (IoU 0.5). It costs one forward pass per tile, so it is reported with its speed.
- RF-DETR returns at most 300 boxes per pass (its query count). Slicing removes that cap on crowded frames.

### Tracking: VisDrone2019-MOT val (7 sequences, 5 scored classes)

Each cell: **MOTA / IDF1 / ID switches**, over all 7 sequences.

| Detector | ByteTrack | BoT-SORT | TrackTrack |
|---|---|---|---|
| YOLO26s | TBD | TBD | TBD |
| YOLO26s + sliced | TBD | TBD | TBD |
| RF-DETR-S | TBD | TBD | TBD |
| RF-DETR-S + sliced | TBD | TBD | TBD |

- **ByteTrack**: motion + IoU association, no camera-motion compensation.
- **BoT-SORT**: adds global camera-motion compensation (sparse optical flow), which matters when the drone itself moves.
- **TrackTrack** (Shim et al., CVPR 2025; Ultralytics' default tracker since 8.4): track-perspective association with a multi-cue cost (HMIoU, confidence, corner angle), iterative assignment and track-aware initialisation, with the same motion compensation.

All cells use the Ultralytics tracker code with its default settings, fed by the same cached detections (threshold 0.1). Rows compare detectors and columns compare trackers. FPS per run (detection + tracking, T4) is in `results/tracking_runs*.json`. Scored like the VisDrone MOT benchmark (pedestrian, car, van, truck, bus; ignored ground truth removed), with class-agnostic matching at IoU >= 0.5 using `motmetrics`. Comparable between runs; not identical to the official MATLAB toolkit.

### CPU / edge benchmark (640 px, batch 1)

| Model | Size (MB) | Inference (ms) | End-to-end (ms) | FPS |
|---|---|---|---|---|
| best.pt (YOLO26s, PyTorch) | TBD | TBD | TBD | TBD |
| best.onnx (YOLO26s, ONNX Runtime) | TBD | TBD | TBD | TBD |
| best.pt + sliced | TBD | - | TBD | TBD |
| rfdetr_best.pth (RF-DETR-S, PyTorch) | TBD | - | TBD | TBD |

Measured on: *your CPU, e.g. AMD Ryzen 5 7530U, 16 GB RAM, Windows 11*. Rows without an inference column are timed end to end with a wall clock.

### What I learned

<!-- 3-5 bullets after you see the results, e.g.: -->
- CNN vs transformer on tiny objects: does RF-DETR's DINOv2 backbone beat YOLO26 on AP small, and at what speed cost?
- How much sliced inference buys each detector on small objects, and what it costs in FPS on GPU and CPU.
- Whether better detections (RF-DETR, slicing) lower ID switches more than a better tracker (BoT-SORT's motion compensation, TrackTrack's association) does.
- Where both detectors still fail (tiny pedestrians? dense traffic? motion blur?) and what you would change for a real onboard computer.

## Quick start

```bash
git clone https://github.com/evliyaaa/drone-vision.git
cd drone-vision
pip install -r requirements.txt

# Download trained weights from the Releases page into weights/
python app.py --weights weights/best.pt          # demo at http://127.0.0.1:7860
```

## Reproduce

Training needs a GPU. There are notebooks for two free T4 options, Google Colab and Kaggle:

| Step | Google Colab | Kaggle |
|---|---|---|
| Train YOLO26s | [colab_yolo_train.ipynb](notebooks/colab_yolo_train.ipynb) | [kaggle_train.ipynb](notebooks/kaggle_train.ipynb) (all YOLO steps in one) |
| YOLO26s evaluation, tracking, ONNX, GIF (uses the trained `best.pt`) | [colab_yolo_post.ipynb](notebooks/colab_yolo_post.ipynb) | (included above) |
| RF-DETR-S: train, evaluate, track | [colab_rfdetr.ipynb](notebooks/colab_rfdetr.ipynb) | [kaggle_rfdetr.ipynb](notebooks/kaggle_rfdetr.ipynb) |

**Colab** keeps everything that must survive a disconnect on Google Drive (`MyDrive/drone-vision/`): training checkpoints (`runs/`), results, assets and weights (`outputs/`), and the VisDrone-MOT zip. The dataset itself lives on the local disk (`/content/datasets`). After a disconnect, reconnect and **Run all** again:
- Training resumes from the last epoch: `last.pt` for YOLO, `last.ckpt` for RF-DETR.
- Finished evaluations and tracked sequences are skipped.

Each notebook ends by writing `MyDrive/drone-vision/outputs.zip`. Unzip it into the repo.

Run the RF-DETR notebook with `SMOKE_TEST = True` first to measure epoch time.

```bash
# 1. Train (VisDrone downloads and converts automatically, ~2 GB); --resume continues from last.pt
python scripts/train.py --model yolo26s.pt --epochs 50 --imgsz 640 --batch 16 --device 0 --resume

# 2. Detection metrics incl. small / medium / large AP
python scripts/eval_detection.py --weights weights/best.pt --data-dir datasets/VisDrone --split val \
    --out results/detection_yolo26s.json

# 3. Tracking: one detector, three trackers; --det-cache runs the detector once per sequence
python scripts/download_mot.py --out datasets/VisDrone-MOT
for t in bytetrack botsort tracktrack; do
  python scripts/track.py --weights weights/best.pt --tag yolo26s --tracker $t --det-cache cache/yolo26s \
      --source datasets/VisDrone-MOT/val/sequences/uav0000086_00000_v
done
python scripts/eval_tracking.py --gt-dir datasets/VisDrone-MOT/val/annotations \
    --pred-dir results/tracks/yolo26s_bytetrack --pred-dir results/tracks/yolo26s_botsort \
    --pred-dir results/tracks/yolo26s_tracktrack

# 4. Edge: export and benchmark on CPU
python scripts/export.py --weights weights/best.pt --format onnx
python scripts/benchmark.py --models weights/best.pt weights/best.onnx \
    --images datasets/VisDrone/images/val --n 100

# 5. Demo GIF
python scripts/make_gif.py --video results/tracks/yolo26s_botsort/uav0000086_00000_v.mp4 --out assets/demo.gif
```

RF-DETR and sliced inference use the same scripts. `.pth` weights are loaded as RF-DETR, and `--sliced` adds tiling for any detector:

```bash
pip install -r requirements-rfdetr.txt     # RF-DETR needs PyTorch >= 2.6

# Train RF-DETR-S on the same VisDrone copy (builds a symlinked YOLO layout, no second download)
python scripts/train_rfdetr.py --data-dir datasets/VisDrone --size small --resolution 640 --epochs 20

# Detection: plain and sliced, for both detectors
python scripts/eval_detection.py --weights weights/best.pt --sliced --out results/detection_yolo26s_sliced.json
python scripts/eval_detection.py --weights weights/rfdetr_best.pth --out results/detection_rfdetr.json
python scripts/eval_detection.py --weights weights/rfdetr_best.pth --sliced --out results/detection_rfdetr_sliced.json

# Tracking: any detector into the same trackers (outputs to results/tracks/<tag>_<tracker>/)
python scripts/track.py --weights weights/rfdetr_best.pth --sliced --tag rfdetr-sliced --tracker tracktrack \
    --det-cache cache/rfdetr-sliced --source datasets/VisDrone-MOT/val/sequences/uav0000086_00000_v

# README tables from all result files
python scripts/compare.py
```

## Repository layout

```
├── app.py                      # Gradio demo (image detection + video tracking)
├── notebooks/
│   ├── colab_yolo_train.ipynb  # Colab: YOLO26 training, checkpoints on Drive, resumable
│   ├── colab_yolo_post.ipynb   # Colab: YOLO26 eval / tracking / export / GIF from best.pt
│   ├── colab_rfdetr.ipynb      # Colab: RF-DETR train + eval + tracking, resumable
│   ├── kaggle_train.ipynb      # Kaggle: YOLO26 pipeline in one notebook
│   └── kaggle_rfdetr.ipynb     # Kaggle: RF-DETR comparison (second session)
├── scripts/
│   ├── train.py                # fine-tune YOLO26 on VisDrone
│   ├── train_rfdetr.py         # fine-tune RF-DETR on the same data
│   ├── detectors.py            # one interface for YOLO26 / RF-DETR + sliced inference
│   ├── eval_detection.py       # COCO metrics incl. small / medium / large AP (any detector)
│   ├── download_mot.py         # VisDrone-MOT val download
│   ├── track.py                # any detector -> ByteTrack / BoT-SORT / TrackTrack -> video + MOT file
│   ├── eval_tracking.py        # MOTA / IDF1 / ID switches
│   ├── compare.py              # README tables from results/
│   ├── export.py               # ONNX / OpenVINO export
│   ├── benchmark.py            # CPU latency
│   ├── make_gif.py             # README demo GIF
│   └── common.py
├── requirements-rfdetr.txt     # extra install for RF-DETR
├── results/                    # metrics JSON / CSV (committed)
└── assets/                     # demo GIF, training curves
```

## Next steps

- Higher input resolution (960-1280 px), and training on tiles to match sliced inference
- RF-DETR ONNX / TensorRT export, and INT8 quantisation with OpenVINO, with a speed/accuracy table
- Robustness tests: blur, low light, compression artefacts
- Synthetic aerial data and its effect on rare classes

## Data and licence

- **Data:** [VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset) by the AISKYEYE team, Tianjin University. Images are not redistributed in this repo. Please cite:
  > P. Zhu et al., "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI*, 2021.
- **Models:** [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow (Apache-2.0).
- **Sliced inference** follows the idea of F. C. Akyon et al., "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection," *ICIP*, 2022. It is reimplemented in `scripts/detectors.py` so it works with both detectors.
- **Code:** AGPL-3.0, matching the Ultralytics library it builds on.

## Author

**Ovluyaguly Udayev**: AI / computer vision engineer with field experience on defence test systems (MBDA) and production CV at Unilever. [LinkedIn](https://www.linkedin.com/in/YOUR_LINKEDIN) · udayev05@gmail.com
