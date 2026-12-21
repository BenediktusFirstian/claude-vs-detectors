"""Run a specialised detector over the subset and time it on this machine.

    python -m cvd.run_detector rfdetr-nano
    python -m cvd.run_detector yolo26n

Boxes are kept down to a very low score so the full precision-recall curve is
available to the evaluator; operating-point metrics apply a threshold later.
"""

from __future__ import annotations

import argparse
import platform
import time

from PIL import Image
from tqdm import tqdm

from .common import category_maps, image_path, load_subset, write_preds

MIN_SCORE = 0.001
MAX_DETS = 100

RFDETR = {"rfdetr-nano": "RFDETRNano", "rfdetr-small": "RFDETRSmall", "rfdetr-medium": "RFDETRMedium"}
YOLO = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo26m": "yolo26m.pt"}


def build(name: str, cat_ids: list[int]):
    """Return (predict(image) -> [(x1, y1, x2, y2, score, coco_category_id)], parameter count)."""
    if name in RFDETR:
        import rfdetr

        model = getattr(rfdetr, RFDETR[name])()
        valid = set(cat_ids)

        def predict(img):
            d = model.predict(img, threshold=MIN_SCORE)
            # RF-DETR's COCO checkpoints label boxes with the original COCO category ids.
            return [
                (*map(float, box), float(s), int(c))
                for box, s, c in zip(d.xyxy, d.confidence, d.class_id)
                if int(c) in valid
            ]

        inner = getattr(getattr(model, "model", None), "model", None)
        n_params = sum(p.numel() for p in inner.parameters()) if inner is not None else None
        return predict, n_params

    if name in YOLO:
        from ultralytics import YOLO as Ultralytics

        model = Ultralytics(YOLO[name])

        def predict(img):
            r = model.predict(img, conf=MIN_SCORE, max_det=MAX_DETS, verbose=False)[0].boxes
            return [
                (*map(float, box), float(s), cat_ids[int(c)])
                for box, s, c in zip(r.xyxy.tolist(), r.conf.tolist(), r.cls.tolist())
            ]

        return predict, sum(p.numel() for p in model.model.parameters())

    raise SystemExit(f"unknown detector {name!r}; choose from {sorted(RFDETR) + sorted(YOLO)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    args = ap.parse_args()

    subset = load_subset()
    _, cat_ids = category_maps(subset)
    images = subset["images"][: args.limit] if args.limit else subset["images"]
    predict, n_params = build(args.name, cat_ids)

    warm = Image.open(image_path(images[0])).convert("RGB")
    for _ in range(3):  # exclude lazy initialisation from the timings
        predict(warm)

    records = []
    for im in tqdm(images, desc=args.name):
        img = Image.open(image_path(im)).convert("RGB")
        t0 = time.perf_counter()
        dets = predict(img)
        latency = time.perf_counter() - t0
        dets = sorted(dets, key=lambda d: -d[4])[:MAX_DETS]
        records.append(
            {
                "image_id": im["id"],
                "latency_s": latency,
                "detections": [
                    {"category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s}
                    for x1, y1, x2, y2, s, c in dets
                ],
            }
        )

    import torch

    meta = {
        "name": args.name,
        "kind": "detector",
        "params": n_params,
        "device": "cpu",
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
    print("wrote", write_preds(args.name, meta, records))


if __name__ == "__main__":
    main()
