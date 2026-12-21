# Bounding boxes from an API key: Claude vs lightweight object detectors

How good are the bounding boxes you get by simply asking a general-purpose model through an API,
compared with a small detector trained for the job?

This repository benchmarks two Claude models (zero-shot, one Messages API call per image) against
four lightweight real-time detectors (RF-DETR Nano/Small, YOLO26 n/s) on 500 randomly sampled
COCO val2017 images, using the standard COCO protocol. It contains the code, the exact image
sample, every model's raw predictions, and a short paper.

**Paper:** [paper/paper.pdf](paper/paper.pdf)

## Results

500 COCO val2017 images, 3,778 boxes, 80 classes. AP columns are COCO metrics x100 with 95%
bootstrap intervals. Precision, recall and F1 are at IoU >= 0.5 for the boxes each system returns
(detectors thresholded at score 0.5, all of Claude's boxes kept).

| Model | AP | AP50 | AP75 | Precision | Recall | F1 | Mean IoU of matches | Seconds / image | $ / 1k images |
|---|---|---|---|---|---|---|---|---|---|
| RF-DETR-S | **54.1** [51.4, 56.9] | 72.8 | 58.4 | 90.2 | 57.3 | 70.1 | 0.875 | 0.69 | - |
| RF-DETR-N | 48.8 [46.2, 51.5] | 67.8 | 51.1 | 89.1 | 52.0 | 65.7 | 0.866 | 0.39 | - |
| YOLO26-s | 45.9 [43.4, 48.6] | 63.1 | 48.8 | 90.3 | 47.3 | 62.1 | 0.887 | 0.16 | - |
| YOLO26-n | 40.8 [38.4, 43.3] | 57.7 | 43.8 | 92.4 | 36.2 | 52.0 | 0.882 | 0.07 | - |
| Claude Opus 5.5 | 50.0 [47.3, 52.8] | 68.3 | 52.7 | 71.7 | **70.8** | **71.2** | 0.850 | 2.49 | 14.03 |
| Claude Haiku 5.5 | 36.0 [33.3, 38.9] | 53.6 | 36.6 | 68.1 | 53.1 | 59.7 | 0.812 | 1.67 | 0.35 |

Detector times are CPU inference on a laptop (AMD Ryzen 5 7520U, no GPU); Claude times are the
median API round trip. The full tables are in [results/summary.md](results/summary.md) and
[results/metrics.json](results/metrics.json).

![AP, AP50 and AP75 for each model](paper/figures/ap.png)

What the numbers say:

- **Claude Opus 5.5, zero-shot, ties RF-DETR-Nano** on COCO AP (50.0 vs 48.8; paired difference
  +1.3, 95% interval [-0.3, 3.0]), beats both YOLO26 sizes, and is 4.1 points behind RF-DETR-Small.
- **Claude returns more boxes.** It finds 71% of objects against 36-57% for detectors at their
  default threshold, with lower precision (72% vs 89-92%). With each model's threshold tuned,
  RF-DETR-S and Opus have the same F1 (72.7 vs 73.0).
- **Detector boxes are tighter.** 50-59% of their matched boxes reach IoU 0.9, against 45% for Opus
  and 35% for Haiku.
- **The API is slow and not free.** Opus takes a median 2.5 s per image, 4 to 36 times slower than
  the detectors on a laptop CPU, and costs about $14 per 1,000 images.
- **The cheap tier is not a substitute.** Haiku 5.5 costs 40 times less than Opus but scores 36.0
  AP, below the smallest detector.
- **It is not reciting COCO.** Mirroring 90 of the images left to right leaves Opus's score
  unchanged (49.7 vs 49.3 AP on those images).

<p>
  <img src="paper/figures/tradeoff.png" width="46%" alt="AP against seconds per image">
  <img src="paper/figures/iou.png" width="46%" alt="Tightness of matched boxes">
</p>

![Ground truth, RF-DETR-S and Claude Opus 5.5 on three images](paper/figures/qualitative.png)

## Reproduce

Python 3.10 or newer. Everything runs on a CPU; a GPU only makes the detectors faster.

```bash
pip install -r requirements.txt

python -m cvd.data --n 500 --seed 0        # sample COCO val2017, download the 500 images (~80 MB)

python -m cvd.run_detector rfdetr-nano     # also: rfdetr-small, yolo26n, yolo26s
python -m cvd.run_claude claude-opus-5-5   # also: claude-haiku-5-5   (paid API calls)

python -m cvd.evaluate                     # -> results/metrics.json, results/summary.md
python -m cvd.report                       # -> paper/figures/, paper/generated.tex

# optional control: 90 images mirrored left-right, scored against the upright run
python -m cvd.run_claude claude-opus-5-5 --mirror --limit 90
python -m cvd.evaluate --only claude-opus-5-5 claude-opus-5-5-mirror --out mirror
```

The full run made 1,090 Claude requests and cost $8.56 at December 2026 list prices
(Opus 5.5 $7.01, Haiku 5.5 $0.17, mirrored control $1.38).

The Claude runner reads credentials from the environment (`ANTHROPIC_API_KEY`, or an
`ant auth login` profile). It caches each answered image in `results/preds/<model>.jsonl`, so an
interrupted run resumes without paying twice. Use `--limit 12` for a cheap pilot first.

The predictions used in the paper are committed under `results/preds/`, so the last two commands
reproduce every number, table and figure without calling any model.

To build the PDF: `cd paper && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper`.

## How Claude is asked

One request per image: the unmodified JPEG plus a single instruction listing the 80 COCO category
names and asking for every instance as a tight box in absolute pixel coordinates with a confidence.
The reply is constrained to a JSON schema (structured outputs) whose label is an enum of the 80
names. No examples, no tiling, no second pass. The prompt is in
[cvd/run_claude.py](cvd/run_claude.py).

Two details matter for anyone adapting this:

- **Ask for absolute pixels, not normalised coordinates.** Anthropic's
  [coordinates guide](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
  says Claude does poorly with 0-1 or 0-1000 coordinates.
- **Mind the resize.** Claude downsizes images above its vision limits, and coordinates then refer
  to the resized image. COCO images are small enough not to be resized; for larger images the
  runner pre-resizes to exactly the size the API would use and scales the boxes back
  (`resized_size` in [cvd/common.py](cvd/common.py)).

## Layout

| Path | What |
|---|---|
| `cvd/data.py` | seeded sample of COCO val2017 and image download |
| `cvd/run_detector.py` | RF-DETR / YOLO26 inference and CPU timing |
| `cvd/run_claude.py` | Claude Messages API runner (prompt, schema, cost accounting) |
| `cvd/evaluate.py` | COCO AP, operating-point metrics, bootstrap intervals |
| `cvd/report.py` | figures and LaTeX tables |
| `data/subset.json` | ground truth for the 500 sampled images (masks removed) |
| `results/` | raw predictions, `metrics.json`, `summary.md` |
| `paper/` | LaTeX source, figures and PDF |

## Caveats

- The detectors were trained on COCO and are tested on COCO; Claude is zero-shot. This is the
  detectors' home ground.
- 500 images is a small sample, chosen because each Claude prediction is a paid call. Intervals are
  reported; small differences are not meaningful.
- Detector timings are from a laptop CPU. On a GPU these models run in a few milliseconds.
- API models change. The numbers describe the named model versions in December 2026.

## Licences

Code in this repository: MIT. COCO annotations (`data/subset.json`): CC BY 4.0, from
[cocodataset.org](https://cocodataset.org); the images are downloaded from COCO and are not
redistributed here, except for the few shown in the qualitative figure. RF-DETR code and the
checkpoints used are Apache-2.0. Ultralytics YOLO26 is AGPL-3.0: it is an optional dependency,
used only by `cvd/run_detector.py`, and its licence applies if you run or redistribute that part.
