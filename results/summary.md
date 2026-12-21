Scored on 500 COCO val2017 images (3778 non-crowd boxes). AP columns are COCO metrics x100. P/R/F1 and mean IoU are at IoU >= 0.5, with detectors thresholded at score >= 0.5 and Claude's boxes all kept.

| Model | AP | AP50 | AP75 | AP-S | AP-M | AP-L | P | R | F1 | mean IoU (TP) | latency (s, median) | $ / 1k images |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rfdetr-small | 54.1 | 72.8 | 58.4 | 32.8 | 64.2 | 76.1 | 90.2 | 57.3 | 70.1 | 0.875 | 0.69 | - |
| rfdetr-nano | 48.8 | 67.8 | 51.1 | 25.7 | 57.9 | 72.7 | 89.1 | 52.0 | 65.7 | 0.866 | 0.39 | - |
| yolo26s | 45.9 | 63.1 | 48.8 | 26.7 | 55.2 | 62.8 | 90.3 | 47.3 | 62.1 | 0.887 | 0.16 | - |
| yolo26n | 40.8 | 57.7 | 43.8 | 18.7 | 47.6 | 60.7 | 92.4 | 36.2 | 52.0 | 0.882 | 0.07 | - |
| claude-opus-5-5 | 50.0 | 68.3 | 52.7 | 27.0 | 61.7 | 70.9 | 71.7 | 70.8 | 71.2 | 0.850 | 2.49 | 14.03 |
| claude-haiku-5-5 | 36.0 | 53.6 | 36.6 | 14.3 | 42.0 | 62.5 | 68.1 | 53.1 | 59.7 | 0.812 | 1.67 | 0.35 |
