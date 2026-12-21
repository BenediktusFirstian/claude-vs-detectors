"""Score every predictions file in results/preds/ against the subset ground truth.

    python -m cvd.evaluate

Writes results/metrics.json and results/summary.md (with --out X: metrics-X.json, summary-X.md).

Two families of numbers are produced, both from the official COCO matching
(pycocotools), so crowd regions and the 100-boxes-per-image cap are handled the
standard way:

* Ranking metrics: COCO AP, AP50, AP75, AP by object size, AR@100. These need a
  score per box. Detectors supply one natively; Claude is asked for a confidence.
* Operating-point metrics at IoU >= 0.5: precision, recall, F1 and the mean IoU of
  matched boxes, taken at a score threshold. They describe the boxes a user would
  actually keep, and do not depend on how well the scores rank.

95% intervals are percentile bootstrap over images, with the same resampled
image sets for every model.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import random

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .common import PREDS, RESULTS, SUBSET

DETECTOR_THRESHOLD = 0.5
SIZES = ("small", "medium", "large")


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def iou_xywh(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def run_cocoeval(gt: COCO, dets: list[dict], img_ids: list[int]) -> COCOeval | None:
    if not dets:
        return None
    dt = quiet(gt.loadRes, dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = img_ids
    quiet(ev.evaluate)
    quiet(ev.accumulate)
    quiet(ev.summarize)
    return ev


def ap_from(ev: COCOeval) -> tuple[float, float, float]:
    """(AP@[.5:.95], AP50, AP75) for area=all from an accumulated COCOeval."""
    prec = ev.eval["precision"][:, :, :, 0, -1]  # [iou, recall, category]

    def mean(p):
        p = p[p > -1]
        return float(p.mean()) if p.size else 0.0

    return mean(prec), mean(prec[0]), mean(prec[5])


def bootstrap_ap(ev: COCOeval, resamples: list[np.ndarray]) -> np.ndarray:
    """Re-accumulate AP on resampled image sets by re-using the per-image matches."""
    n_img, n_area = len(ev.params.imgIds), len(ev.params.areaRng)
    n_cat = len(ev.params.catIds)
    base = ev.evalImgs
    b = copy.copy(ev)
    b.params, b._paramsEval = copy.deepcopy(ev.params), copy.deepcopy(ev._paramsEval)
    for p in (b.params, b._paramsEval):
        p.imgIds = list(range(n_img))
        p.areaRng, p.areaRngLbl = [p.areaRng[0]], [p.areaRngLbl[0]]
        p.maxDets = [p.maxDets[-1]]
    out = np.zeros((len(resamples), 3))
    for r, idx in enumerate(resamples):
        b.evalImgs = [base[k * n_area * n_img + i] for k in range(n_cat) for i in idx]
        quiet(b.accumulate)
        out[r] = ap_from(b)
    return out


def flatten(ev: COCOeval, gt: COCO) -> dict:
    """Per-detection and per-image arrays from the area=all matches."""
    n_img, n_area, n_cat = len(ev.params.imgIds), len(ev.params.areaRng), len(ev.params.catIds)
    dt_anns = ev.cocoDt.anns
    img, score, tp50, tp75, counted, miou = [], [], [], [], [], []
    n_gt = np.zeros(n_img)
    size_gt = {s: [] for s in SIZES}  # per GT box of that size: score of its matched detection, or -1
    for k in range(n_cat):
        for i in range(n_img):
            e = ev.evalImgs[k * n_area * n_img + i]
            if e is not None:
                n_gt[i] += int((~np.asarray(e["gtIgnore"], bool)).sum())
                for d, dt_id in enumerate(e["dtIds"]):
                    m50, ig = e["dtMatches"][0][d], e["dtIgnore"][0][d]
                    img.append(i)
                    score.append(e["dtScores"][d])
                    counted.append(not ig)
                    tp50.append(m50 > 0 and not ig)
                    tp75.append(e["dtMatches"][5][d] > 0 and not e["dtIgnore"][5][d])
                    is_tp = m50 > 0 and not ig
                    miou.append(iou_xywh(dt_anns[dt_id]["bbox"], gt.anns[int(m50)]["bbox"]) if is_tp else np.nan)
            for a, s in enumerate(SIZES, start=1):
                e = ev.evalImgs[(k * n_area + a) * n_img + i]
                if e is None:
                    continue
                by_id = dict(zip(e["dtIds"], e["dtScores"]))
                for g, ignored in enumerate(e["gtIgnore"]):
                    if not ignored:
                        m = e["gtMatches"][0][g]
                        size_gt[s].append(by_id[m] if m > 0 else -1.0)
    return {
        "img": np.asarray(img, int),
        "score": np.asarray(score, float),
        "counted": np.asarray(counted, bool),
        "tp50": np.asarray(tp50, bool),
        "tp75": np.asarray(tp75, bool),
        "iou": np.asarray(miou, float),
        "n_gt": n_gt,
        "size_gt": {s: np.asarray(v, float) for s, v in size_gt.items()},
    }


def interval(boots: np.ndarray, point) -> tuple[np.ndarray, np.ndarray]:
    """95% bootstrap interval, shifted by the bootstrap bias (mean of the resampled
    statistic minus the full-sample value). AP is biased upward under resampling,
    because categories that draw no ground truth drop out of the mean, and rare
    categories tend to be the hard ones; the shift re-centres the interval."""
    boots = np.asarray(boots, float)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    bias = boots.mean(axis=0) - np.asarray(point, float)
    return lo - bias, hi - bias


def prf(tp: float, fp: float, n_gt: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def operating_point(flat: dict, thr: float, resamples: list[np.ndarray]) -> dict:
    keep = flat["counted"] & (flat["score"] >= thr)
    n_img = len(flat["n_gt"])
    tp_img = np.bincount(flat["img"][keep & flat["tp50"]], minlength=n_img).astype(float)
    fp_img = np.bincount(flat["img"][keep & ~flat["tp50"]], minlength=n_img).astype(float)
    tp75_img = np.bincount(flat["img"][keep & flat["tp75"]], minlength=n_img).astype(float)
    p, r, f1 = prf(tp_img.sum(), fp_img.sum(), flat["n_gt"].sum())
    boots = np.array([prf(tp_img[i].sum(), fp_img[i].sum(), flat["n_gt"][i].sum()) for i in resamples])
    ious = flat["iou"][keep & flat["tp50"]]
    lo, hi = interval(boots, (p, r, f1)) if len(boots) else (np.zeros(3), np.zeros(3))
    return {
        "threshold": thr,
        "precision": p,
        "recall": r,
        "f1": f1,
        "precision_ci": [lo[0], hi[0]],
        "recall_ci": [lo[1], hi[1]],
        "f1_ci": [lo[2], hi[2]],
        "recall_iou75": float(tp75_img.sum() / flat["n_gt"].sum()) if flat["n_gt"].sum() else 0.0,
        "mean_iou_tp": float(ious.mean()) if ious.size else 0.0,
        "median_iou_tp": float(np.median(ious)) if ious.size else 0.0,
        "frac_tp_iou75": float((ious >= 0.75).mean()) if ious.size else 0.0,
        "frac_tp_iou90": float((ious >= 0.90).mean()) if ious.size else 0.0,
        "boxes_per_image": float(keep.sum() / n_img),
        "recall_by_size": {s: float((v >= thr).mean()) if v.size else 0.0 for s, v in flat["size_gt"].items()},
        "tp_ious": [round(float(x), 4) for x in ious],
    }


def best_f1_threshold(flat: dict) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    n_gt = flat["n_gt"].sum()
    best = max(
        grid,
        key=lambda t: prf(
            (flat["counted"] & (flat["score"] >= t) & flat["tp50"]).sum(),
            (flat["counted"] & (flat["score"] >= t) & ~flat["tp50"]).sum(),
            n_gt,
        )[2],
    )
    return float(best)


def evaluate_model(gt: COCO, pred: dict, img_ids: list[int], resamples: list[np.ndarray]) -> dict:
    meta, wanted = pred["meta"], set(img_ids)
    records = [r for r in pred["images"] if r["image_id"] in wanted]
    dets = [{"image_id": r["image_id"], **d} for r in records for d in r["detections"]]
    out = {"name": meta["name"], "kind": meta["kind"], "meta": {k: v for k, v in meta.items() if k != "prompt"}}
    out["n_images"] = len(records)
    out["n_detections"] = len(dets)

    lat = np.array([r["latency_s"] for r in records if "latency_s" in r])
    out["latency_s"] = {
        "mean": float(lat.mean()),
        "median": float(np.median(lat)),
        "p90": float(np.percentile(lat, 90)),
    }
    if meta["kind"] == "claude":
        used = [r["usage"] for r in records if "usage" in r]
        tin, tout = sum(u["input_tokens"] for u in used), sum(u["output_tokens"] for u in used)
        pin, pout = meta["price_per_mtok"]["input"], meta["price_per_mtok"]["output"]
        out["tokens_per_image"] = {"input": tin / len(records), "output": tout / len(records)}
        out["cost_per_1k_images_usd"] = None if pin is None else (tin * pin + tout * pout) / 1e6 / len(records) * 1000
        out["failed"] = sum("error" in r for r in records)

    ev = run_cocoeval(gt, dets, img_ids)
    if ev is None:
        out["coco"] = dict.fromkeys(("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100"), 0.0)
        return out
    s = ev.stats
    out["coco"] = {
        "AP": s[0], "AP50": s[1], "AP75": s[2],
        "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5], "AR100": s[8],
    }  # fmt: skip
    boots = bootstrap_ap(ev, resamples)
    out["_ap_boot"] = boots[:, 0]
    if len(boots):
        lo, hi = interval(boots, (s[0], s[1], s[2]))
        out["coco_ci"] = {k: [float(lo[j]), float(hi[j])] for j, k in enumerate(("AP", "AP50", "AP75"))}

    flat = flatten(ev, gt)
    native = 0.0 if meta["kind"] == "claude" else DETECTOR_THRESHOLD
    out["operating_point"] = operating_point(flat, native, resamples)
    out["best_f1_point"] = operating_point(flat, best_f1_threshold(flat), resamples)
    del out["best_f1_point"]["tp_ious"]

    if meta["kind"] == "claude":
        # How much of Claude's AP comes from its self-reported confidences? Re-score
        # with every box given the same score, in a fixed random order.
        rng = random.Random(0)
        shuffled = [{**d, "score": 1.0} for d in dets]
        rng.shuffle(shuffled)
        flat_ev = run_cocoeval(gt, shuffled, img_ids)
        out["coco_no_confidence"] = {"AP": flat_ev.stats[0], "AP50": flat_ev.stats[1], "AP75": flat_ev.stats[2]}
    return out


def summary_table(models: list[dict]) -> str:
    head = (
        "| Model | AP | AP50 | AP75 | AP-S | AP-M | AP-L | P | R | F1 | mean IoU (TP) | latency (s, median) | $ / 1k images |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for m in models:
        c, o = m["coco"], m.get("operating_point", {})
        cost = m.get("cost_per_1k_images_usd")
        rows.append(
            f"| {m['name']} | {100 * c['AP']:.1f} | {100 * c['AP50']:.1f} | {100 * c['AP75']:.1f} | "
            f"{100 * c['AP_small']:.1f} | {100 * c['AP_medium']:.1f} | {100 * c['AP_large']:.1f} | "
            f"{100 * o.get('precision', 0):.1f} | {100 * o.get('recall', 0):.1f} | {100 * o.get('f1', 0):.1f} | "
            f"{o.get('mean_iou_tp', 0):.3f} | {m['latency_s']['median']:.2f} | "
            f"{'-' if cost is None else f'{cost:.2f}'} |"
        )
    return head + "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--only", nargs="*", help="evaluate only these prediction names")
    ap.add_argument("--out", default="", help="suffix for the output files, e.g. 'mirror' for an ablation")
    args = ap.parse_args()

    gt = quiet(COCO, str(SUBSET))
    preds = {}
    for path in sorted(PREDS.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            p = json.load(f)
        # Ablation runs cover fewer images; they are scored only when named with --only.
        if (p["meta"]["name"] in args.only) if args.only else not p["meta"].get("ablation"):
            preds[p["meta"]["name"]] = p
    if not preds:
        raise SystemExit("no prediction files in results/preds/")

    common = set(gt.getImgIds())
    for p in preds.values():
        common &= {r["image_id"] for r in p["images"]}
    img_ids = sorted(common)
    if len(img_ids) < len(gt.getImgIds()):
        print(f"note: scoring the {len(img_ids)} images every model has (subset has {len(gt.getImgIds())})")

    rng = np.random.default_rng(0)
    resamples = [rng.integers(0, len(img_ids), len(img_ids)) for _ in range(args.bootstrap)]

    models = []
    for name, p in preds.items():
        print("evaluating", name)
        models.append(evaluate_model(gt, p, img_ids, resamples))
    models.sort(key=lambda m: (m["kind"] != "detector", -m["coco"]["AP"]))

    # Paired bootstrap of the AP gap between every Claude run and every detector.
    boots = {m["name"]: m.pop("_ap_boot", None) for m in models}
    gaps = []
    for c in (m for m in models if m["kind"] == "claude"):
        for d in (m for m in models if m["kind"] == "detector"):
            if boots[c["name"]] is not None and boots[d["name"]] is not None and len(boots[c["name"]]):
                diff = boots[c["name"]] - boots[d["name"]]
                gap = c["coco"]["AP"] - d["coco"]["AP"]
                lo, hi = interval(diff, gap)
                gaps.append(
                    {"claude": c["name"], "detector": d["name"], "claude_minus_detector_ap": gap,
                     "ci": [float(lo), float(hi)], "share_of_resamples_claude_ahead": float((diff > 0).mean())}
                )  # fmt: skip

    n_gt = sum(1 for a in gt.dataset["annotations"] if a["image_id"] in common and not a["iscrowd"])
    result = {
        "n_images": len(img_ids),
        "n_gt_boxes": n_gt,
        "bootstrap": args.bootstrap,
        "detector_threshold": DETECTOR_THRESHOLD,
        "models": models,
        "ap_gaps": gaps,
    }
    RESULTS.mkdir(exist_ok=True)
    suffix = f"-{args.out}" if args.out else ""
    with open(RESULTS / f"metrics{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    table = summary_table(models)
    (RESULTS / f"summary{suffix}.md").write_text(
        f"Scored on {len(img_ids)} COCO val2017 images ({n_gt} non-crowd boxes). AP columns are COCO "
        f"metrics x100. P/R/F1 and mean IoU are at IoU >= 0.5, with detectors thresholded at score >= "
        f"{DETECTOR_THRESHOLD} and Claude's boxes all kept.\n\n" + table,
        encoding="utf-8",
    )
    print("\n" + table)


if __name__ == "__main__":
    main()
