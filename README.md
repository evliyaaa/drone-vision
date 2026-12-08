# Drone Vision Pipeline: small-object detection and tracking from aerial video

![Demo: YOLO26s + BoT-SORT tracking on VisDrone-MOT, with track IDs](assets/demo.gif)

An end-to-end computer vision pipeline for drone footage: **detect** tiny objects, **track** them while the camera moves, and **run on a CPU** like an onboard computer. Built on public data (VisDrone2019) for dual-use applications such as traffic monitoring, search and rescue and infrastructure inspection.

| | |
|---|---|
| Detector | **YOLO26s** fine-tuned on VisDrone2019-DET (10 classes); an RF-DETR-S (transformer) comparison is built and tested, its GPU run is a [next step](#next-steps) |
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
    B[YOLO26s detector<br/>fine-tuned on VisDrone] --> C{Tracker}
    C -->|ByteTrack| D[Tracks + IDs]
    C -->|BoT-SORT + motion compensation| D
    C -->|TrackTrack| D
    D --> E[Annotated video / MOT file]
    B --> F[ONNX export] --> G[CPU benchmark]
```

## Results

YOLO26s fine-tuned for 50 epochs at 640 px (batch 16, seed 0) on a Colab T4 with Ultralytics 8.4.220. Raw numbers: [`results/`](results/); all tables below: [`results/comparison.md`](results/comparison.md).

### Detection: VisDrone2019-DET val (548 images, 640 px)

| Model | mAP50 | mAP50-95 | AP small | AP medium | AP large | AR small | ms / image (T4) |
|---|---|---|---|---|---|---|---|
| YOLO26s | 0.365 | 0.213 | 0.123 | 0.318 | **0.492** | 0.199 | **13** |
| YOLO26s + sliced inference | **0.453** | **0.268** | **0.186** | **0.365** | 0.479 | **0.331** | 76 |

**69 %** of ground-truth boxes in VisDrone val are *small* (< 32 x 32 px), so **AP small** is the column to read. Sliced inference raises it by **51 %** (0.123 → 0.186) and small-object recall by 66 %, for about 6x the GPU time.

| AP50 per class | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26s | 0.44 | 0.31 | 0.12 | 0.78 | 0.34 | 0.34 | 0.25 | 0.11 | 0.49 | 0.46 |
| YOLO26s + sliced | 0.60 | 0.40 | 0.21 | 0.86 | 0.45 | 0.39 | 0.33 | 0.16 | 0.58 | 0.55 |

- Same COCO evaluation code (pycocotools, up to 500 detections per image) for every row. Ultralytics' built-in validation reports 0.398 mAP50 / 0.229 mAP50-95 for the same weights; its metric implementation differs from pycocotools, so only the pycocotools numbers are compared here.
- Sliced inference: overlapping 640 px tiles (20 % overlap) at full resolution, plus the downscaled full frame. Boxes cut by an inner tile edge are dropped, and the rest are merged with class-wise NMS (IoU 0.5).

<details>
<summary>Training curves and sample predictions</summary>

![Training curves](assets/results.png)
![Predictions on a validation batch](assets/val_batch0_pred.jpg)
</details>

### Tracking: VisDrone2019-MOT val (7 sequences, 2,846 frames, 5 scored classes)

Each cell: **MOTA / IDF1 / ID switches** over all 7 sequences, with ignored regions filtered as in the official toolkit. ByteTrack and BoT-SORT use detection threshold 0.4, their best in the sweep below; TrackTrack uses the default 0.1 (it moves by less than 0.5 points across thresholds).

| Detector | ByteTrack | BoT-SORT | TrackTrack |
|---|---|---|---|
| YOLO26s | 37.9 / 53.7 / 757 | 40.5 / **61.8** / 275 | **43.3** / 60.4 / **70** |
| YOLO26s + sliced | 18.9 / 49.0 / 1173 | 18.7 / 57.3 / 533 | 37.0 / 61.3 / 180 |

Throughput on the T4 (detection + tracking, Colab's 2 CPU cores): **45 FPS** with ByteTrack, **19 FPS** with BoT-SORT and TrackTrack, whose camera-motion compensation (sparse optical flow on the full frame) runs on the CPU. With sliced detection: 4–5 FPS.

<details>
<summary>Detection-threshold sweep (MOTA / IDF1 / ID switches)</summary>

| Detector, threshold | ByteTrack | BoT-SORT | TrackTrack |
|---|---|---|---|
| YOLO26s, 0.1 | 29.6 / 51.4 / 975 | 30.3 / 58.1 / 404 | 43.3 / 60.4 / 70 |
| YOLO26s, 0.25 | 32.2 / 52.3 / 965 | 33.2 / 59.5 / 416 | 43.3 / 60.4 / 70 |
| YOLO26s, 0.4 | 37.9 / 53.7 / 757 | 40.5 / 61.8 / 275 | 42.9 / 60.2 / 67 |
| YOLO26s + sliced, 0.1 | -3.9 / 44.3 / 1392 | -9.3 / 50.7 / 764 | 37.0 / 61.3 / 180 |
| YOLO26s + sliced, 0.25 | 3.6 / 45.9 / 1456 | 0.1 / 52.6 / 812 | 37.0 / 61.3 / 180 |
| YOLO26s + sliced, 0.4 | 18.9 / 49.0 / 1173 | 18.7 / 57.3 / 533 | 37.7 / 61.0 / 178 |

Per-sequence numbers, precision and recall: [`results/tracking_metrics.csv`](results/tracking_metrics.csv), [`results/tracking_metrics_conf_sweep.csv`](results/tracking_metrics_conf_sweep.csv). The same runs scored without ignored-region filtering: [`results/tracking_unfiltered.csv`](results/tracking_unfiltered.csv).
</details>

- **ByteTrack**: motion + IoU association, no camera-motion compensation.
- **BoT-SORT**: adds global camera-motion compensation (sparse optical flow), which matters when the drone itself moves.
- **TrackTrack** (Shim et al., CVPR 2025; Ultralytics' default tracker since 8.4): track-perspective association with a multi-cue cost (HMIoU, confidence, corner angle), iterative assignment and track-aware initialisation, with the same motion compensation.

All trackers use Ultralytics' default settings and are fed the same cached detections, so rows compare detectors and columns compare trackers. Scored like the VisDrone MOT benchmark (pedestrian, car, van, truck, bus; ignored ground truth removed), with class-agnostic matching at IoU >= 0.5 using `motmetrics`. Like the official toolkit's `dropObjects.m`, ground truth and predictions with >= 50 % of their area inside *ignored regions* or "others" boxes (e.g. distant crowds, parked cars) are removed before matching. 11–18 % of the ByteTrack / BoT-SORT boxes fell in such regions (2–11 % for TrackTrack), and without this filter the sliced runs were scored 9–31 MOTA points lower. The official toolkit matches per class, so the numbers are comparable between runs here but not identical to it.

### CPU / edge benchmark (YOLO26s, 640 px, batch 1, 100 val images)

| Model | Size (MB) | Inference (ms) | End-to-end (ms) | FPS |
|---|---|---|---|---|
| best.pt (PyTorch) | 20.3 | 108.6 | 111.8 | 8.9 |
| best.onnx (ONNX Runtime, static 640x640 input) | 38.2 | 167.4 | 174.3 | 5.7 |
| **best_dynamic.onnx** (ONNX Runtime, dynamic input) | 38.7 | **76.6** | **81.5** | **12.3** |
| best.pt + sliced inference (30 images) | 20.3 | - | 1202 | 0.8 |
| best_dynamic.onnx + sliced inference (30 images) | 38.7 | - | 844 | 1.2 |

Measured on an **AMD Ryzen 5 7530U** (6 cores, 8 GB RAM, Windows 11, on AC power), PyTorch 2.15 CPU, ONNX Runtime 1.32, Ultralytics 8.4.220. The sliced rows are timed end to end with a wall clock. Full CSVs: [`results/benchmark.csv`](results/benchmark.csv), [`results/benchmark_sliced.csv`](results/benchmark_sliced.csv).

### What I learned

<!-- Draft from the numbers: rewrite in your own words. -->
- **Tiny objects are the whole problem.** 69 % of the boxes are under 32 x 32 px. The model reaches 0.49 AP on large objects but only 0.12 on small ones, and the weakest classes (bicycle, awning-tricycle, people) are the smallest.
- **Sliced inference is the biggest single gain, but not free.** It gives +51 % AP small and +0.09 mAP50 with no retraining, but costs 6x GPU time and about 10x CPU time (1.2 FPS on a laptop CPU, even with ONNX). Onboard, it only makes sense for selected frames or regions.
- **Slicing helps tracking recall and identities, not MOTA.** With TrackTrack, sliced detection reaches 61.3 IDF1 and 61 % recall (vs 60.4 IDF1 and 51 % recall without slicing), but MOTA is lower (37.0 vs 43.3) because it also adds confident false positives. My first scoring made slicing look far worse: 11–18 % of the predicted boxes sat in VisDrone's *ignored regions* and were counted as false positives until I filtered them like the official toolkit. Evaluation details can flip a conclusion.
- **Tracker choice and thresholds matter as much as the detector.** At the default threshold, TrackTrack makes 14x fewer ID switches than ByteTrack. Raising the threshold to 0.4 lifts BoT-SORT's MOTA from 30 to 40, and camera-motion compensation cuts ID switches by about 60 %, but at a ~2.4x throughput cost on a small CPU.
- **Export details decide edge speed.** A static 640x640 ONNX model was *slower* than PyTorch because 16:9 frames were padded to squares. A dynamic-shape export ran 1.4x faster than PyTorch (12.3 FPS on a laptop CPU).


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
| RF-DETR-S: train, evaluate, track (not yet run, see [Next steps](#next-steps)) | [colab_rfdetr.ipynb](notebooks/colab_rfdetr.ipynb) | [kaggle_rfdetr.ipynb](notebooks/kaggle_rfdetr.ipynb) |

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
python scripts/export.py --weights weights/best.pt --format onnx --dynamic
python scripts/benchmark.py --models weights/best.pt weights/best.onnx \
    --images datasets/VisDrone/images/val --n 100

# 5. Demo GIF
python scripts/make_gif.py --video results/tracks/yolo26s_botsort/uav0000086_00000_v.mp4 --out assets/demo.gif
```

Sliced inference and the RF-DETR comparison use the same scripts: `--sliced` adds tiling for any detector, and `.pth` weights are loaded as RF-DETR. The RF-DETR commands below are tested but not yet run at full scale (see [Next steps](#next-steps)):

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

- **RF-DETR-S comparison** (transformer detector, DINOv2 backbone, Apache-2.0). Training, evaluation and tracking are implemented and tested end to end on a small run ([`scripts/train_rfdetr.py`](scripts/train_rfdetr.py), [`notebooks/colab_rfdetr.ipynb`](notebooks/colab_rfdetr.ipynb), resumable). It needs a GPU run (about 20 epochs on a T4) to add RF-DETR rows, plain and sliced, to every table above: CNN vs transformer on tiny objects. RF-DETR returns at most 300 boxes per image (its query count), which slicing lifts on crowded frames.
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
