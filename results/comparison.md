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
| yolo26s | 18.7 / 48.6 / 997 | 17.1 / 54.4 / 419 | 41.9 / 59.7 / 70 |
| yolo26s-sliced | -30.3 / 39.9 / 1423 | -40.2 / 45.0 / 784 | 27.1 / 58.1 / 186 |
| yolo26s-c0.25 | 22.5 / 49.6 / 985 | 21.9 / 56.2 / 427 | 41.9 / 59.7 / 70 |
| yolo26s-c0.4 | 31.9 / 51.8 / 772 | 33.8 / 59.5 / 282 | 41.8 / 59.6 / 67 |
| yolo26s-sliced-c0.25 | -20.1 / 41.6 / 1488 | -27.2 / 47.2 / 835 | 27.1 / 58.1 / 186 |
| yolo26s-sliced-c0.4 | 1.1 / 45.1 / 1202 | -1.0 / 52.4 / 549 | 28.6 / 58.1 / 184 |

| Detector + tracker | MOTA | IDF1 | ID switches | Precision | Recall |
|---|---|---|---|---|---|
| yolo26s_bytetrack | 18.7 | 48.6 | 997 | 59.9 | 60.8 |
| yolo26s_botsort | 17.1 | 54.4 | 419 | 57.9 | 64.8 |
| yolo26s_tracktrack | 41.9 | 59.7 | 70 | 85.6 | 50.5 |
| yolo26s-sliced_bytetrack | -30.3 | 39.9 | 1423 | 41.3 | 67.1 |
| yolo26s-sliced_botsort | -40.2 | 45.0 | 784 | 39.2 | 70.8 |
| yolo26s-sliced_tracktrack | 27.1 | 58.1 | 186 | 64.4 | 60.9 |
| yolo26s-c0.25_bytetrack | 22.5 | 49.6 | 985 | 62.4 | 59.9 |
| yolo26s-c0.25_botsort | 21.9 | 56.2 | 427 | 60.7 | 63.5 |
| yolo26s-c0.25_tracktrack | 41.9 | 59.7 | 70 | 85.6 | 50.5 |
| yolo26s-c0.4_bytetrack | 31.9 | 51.8 | 772 | 70.6 | 56.4 |
| yolo26s-c0.4_botsort | 33.8 | 59.5 | 282 | 70.2 | 59.5 |
| yolo26s-c0.4_tracktrack | 41.8 | 59.6 | 67 | 86.6 | 49.5 |
| yolo26s-sliced-c0.25_bytetrack | -20.1 | 41.6 | 1488 | 44.0 | 66.0 |
| yolo26s-sliced-c0.25_botsort | -27.2 | 47.2 | 835 | 42.1 | 69.4 |
| yolo26s-sliced-c0.25_tracktrack | 27.1 | 58.1 | 186 | 64.4 | 60.9 |
| yolo26s-sliced-c0.4_bytetrack | 1.1 | 45.1 | 1202 | 51.1 | 63.3 |
| yolo26s-sliced-c0.4_botsort | -1.0 | 52.4 | 549 | 49.9 | 66.2 |
| yolo26s-sliced-c0.4_tracktrack | 28.6 | 58.1 | 184 | 65.9 | 59.9 |
