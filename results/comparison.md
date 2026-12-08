### Detection

| Model | mAP50 | mAP50-95 | AP small | AP medium | AP large | AR small | ms / image (GPU) |
|---|---|---|---|---|---|---|---|
| yolo26s | 0.365 | 0.213 | 0.123 | 0.318 | 0.492 | 0.199 | 13 |
| yolo26s+sliced | 0.453 | 0.268 | 0.186 | 0.365 | 0.479 | 0.331 | 76 |

AP50 per class:

| Model | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26s | 0.44 | 0.31 | 0.12 | 0.78 | 0.34 | 0.34 | 0.25 | 0.11 | 0.49 | 0.46 |
| yolo26s+sliced | 0.60 | 0.40 | 0.21 | 0.86 | 0.45 | 0.39 | 0.33 | 0.16 | 0.58 | 0.55 |

### Tracking

MOTA / IDF1 / ID switches (OVERALL row of each run):

| Detector | bytetrack | botsort | tracktrack |
|---|---|---|---|
| yolo26s | 29.6 / 51.4 / 975 | 30.3 / 58.1 / 404 | 43.3 / 60.4 / 70 |
| yolo26s-sliced | -3.9 / 44.3 / 1392 | -9.3 / 50.7 / 764 | 37.0 / 61.3 / 180 |
| yolo26s-c0.25 | 32.2 / 52.3 / 965 | 33.2 / 59.5 / 416 | 43.3 / 60.4 / 70 |
| yolo26s-c0.4 | 37.9 / 53.7 / 757 | 40.5 / 61.8 / 275 | 42.9 / 60.2 / 67 |
| yolo26s-sliced-c0.25 | 3.6 / 45.9 / 1456 | 0.1 / 52.6 / 812 | 37.0 / 61.3 / 180 |
| yolo26s-sliced-c0.4 | 18.9 / 49.0 / 1173 | 18.7 / 57.3 / 533 | 37.7 / 61.0 / 178 |

| Detector + tracker | MOTA | IDF1 | ID switches | Precision | Recall |
|---|---|---|---|---|---|
| yolo26s_bytetrack | 29.6 | 51.4 | 975 | 67.1 | 60.9 |
| yolo26s_botsort | 30.3 | 58.1 | 404 | 65.6 | 64.9 |
| yolo26s_tracktrack | 43.3 | 60.4 | 70 | 87.1 | 50.9 |
| yolo26s-sliced_bytetrack | -3.9 | 44.3 | 1392 | 49.3 | 67.0 |
| yolo26s-sliced_botsort | -9.3 | 50.7 | 764 | 47.2 | 70.7 |
| yolo26s-sliced_tracktrack | 37.0 | 61.3 | 180 | 72.0 | 61.0 |
| yolo26s-c0.25_bytetrack | 32.2 | 52.3 | 965 | 69.4 | 60.0 |
| yolo26s-c0.25_botsort | 33.2 | 59.5 | 416 | 68.1 | 63.6 |
| yolo26s-c0.25_tracktrack | 43.3 | 60.4 | 70 | 87.1 | 50.9 |
| yolo26s-c0.4_bytetrack | 37.9 | 53.7 | 757 | 76.3 | 56.6 |
| yolo26s-c0.4_botsort | 40.5 | 61.8 | 275 | 76.1 | 59.6 |
| yolo26s-c0.4_tracktrack | 42.9 | 60.2 | 67 | 87.9 | 49.9 |
| yolo26s-sliced-c0.25_bytetrack | 3.6 | 45.9 | 1456 | 52.2 | 66.0 |
| yolo26s-sliced-c0.25_botsort | 0.1 | 52.6 | 812 | 50.4 | 69.4 |
| yolo26s-sliced-c0.25_tracktrack | 37.0 | 61.3 | 180 | 72.0 | 61.0 |
| yolo26s-sliced-c0.4_bytetrack | 18.9 | 49.0 | 1173 | 59.7 | 63.3 |
| yolo26s-sliced-c0.4_botsort | 18.7 | 57.3 | 533 | 58.6 | 66.2 |
| yolo26s-sliced-c0.4_tracktrack | 37.7 | 61.0 | 178 | 73.2 | 59.9 |
