Scored on 90 COCO val2017 images (790 non-crowd boxes). AP columns are COCO metrics x100. P/R/F1 and mean IoU are at IoU >= 0.5, with detectors thresholded at score >= 0.5 and Claude's boxes all kept.

| Model | AP | AP50 | AP75 | AP-S | AP-M | AP-L | P | R | F1 | mean IoU (TP) | latency (s, median) | $ / 1k images |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | 49.7 | 64.9 | 54.2 | 24.7 | 63.9 | 71.8 | 71.6 | 71.0 | 71.3 | 0.845 | 2.60 | 15.18 |
| claude-opus-5-5-mirror | 49.3 | 65.6 | 52.5 | 23.7 | 63.0 | 72.2 | 70.2 | 71.3 | 70.7 | 0.844 | 2.48 | 15.34 |
