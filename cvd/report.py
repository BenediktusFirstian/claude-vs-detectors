"""Turn results/metrics.json into the paper's figures and LaTeX tables.

    python -m cvd.report

Writes paper/figures/*.pdf (+ .png copies for the README) and paper/generated.tex.
Colour encodes the model family throughout (specialised detector vs Claude);
individual models are always named on an axis or directly on the mark.
"""

from __future__ import annotations

import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from .common import PREDS, RESULTS, ROOT, image_path, load_subset

PAPER = ROOT / "paper"
FIGS = PAPER / "figures"

FAMILY = {"detector": "#257de0", "claude": "#f47230"}
FAMILY_LABEL = {"detector": "Specialised detector", "claude": "Claude (Messages API)"}
GT_COLOR = "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

NAMES = {
    "rfdetr-nano": "RF-DETR-N",
    "rfdetr-small": "RF-DETR-S",
    "rfdetr-medium": "RF-DETR-M",
    "yolo26n": "YOLO26-n",
    "yolo26s": "YOLO26-s",
    "yolo26m": "YOLO26-m",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-fable-5-2": "Claude Fable 5.2",
}


def display(name: str) -> str:
    if name in NAMES:
        return NAMES[name]
    for key, nice in NAMES.items():  # ablation runs: "<model>-<suffix>"
        if name.startswith(key + "-"):
            return f"{nice} ({name[len(key) + 1:]})"
    return name


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlesize": 8.5,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def save(fig, stem: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def family_legend(fig, y: float = 1.0) -> None:
    handles = [Patch(color=FAMILY[k], label=FAMILY_LABEL[k]) for k in FAMILY]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False, fontsize=7.5,
               columnspacing=1.2, handlelength=1.4)


def bar_panels(models: list[dict], keys: list[tuple[str, str]], stem: str, ci: bool) -> None:
    fig, axes = plt.subplots(1, len(keys), figsize=(7.0, 0.36 * len(models) + 0.7), sharey=True)
    labels = [display(m["name"]) for m in models]
    ys = range(len(models))
    for ax, (key, title) in zip(axes, keys):
        vals = [100 * m["coco"][key] for m in models]
        ax.barh(ys, vals, height=0.62, color=[FAMILY[m["kind"]] for m in models])
        top = max(vals)
        for y, m, v in zip(ys, models, vals):
            end = v
            if ci and key in m.get("coco_ci", {}):
                lo, hi = (100 * x for x in m["coco_ci"][key])
                ax.plot([lo, hi], [y, y], color=INK, lw=0.9, solid_capstyle="butt")
                end = hi
            ax.text(end + 0.02 * top, y, f"{v:.1f}", va="center", ha="left", fontsize=7.5)
        ax.set_xlim(0, top * 1.22)
        ax.set_title(title, loc="left")
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(list(ys), labels, color=INK)
    axes[0].invert_yaxis()
    family_legend(fig, 0.98)
    save(fig, stem)


def tradeoff(models: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for m in models:
        x, y = m["latency_s"]["median"], 100 * m["coco"]["AP"]
        ax.scatter([x], [y], s=34, color=FAMILY[m["kind"]], edgecolor="white", linewidth=0.8, zorder=3)
        left = m["kind"] == "detector"  # detectors are labelled on the left, Claude on the right
        ax.annotate(
            display(m["name"]), (x, y), xytext=(-6 if left else 6, 0), textcoords="offset points",
            ha="right" if left else "left", va="center", fontsize=7.5,
        )  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("Median time per image, seconds (log scale)")
    ax.set_ylabel("COCO AP")
    aps = [100 * m["coco"]["AP"] for m in models]
    ax.set_ylim(min(aps) - 6, max(aps) + 4)  # a dot plot, so the axis need not start at zero
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo / 9, hi * 12)  # room for the labels beside each point
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    family_legend(fig, 0.97)
    save(fig, "tradeoff")


def iou_curves(models: list[dict]) -> None:
    """Share of each model's correct boxes (IoU >= 0.5) that are at least as tight as x."""
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    xs = [0.5 + i * 0.005 for i in range(100)]
    styles = {"detector": iter(["-", "--", ":", "-."]), "claude": iter(["-", "--", ":", "-."])}
    handles = []
    for m in models:
        ious = m.get("operating_point", {}).get("tp_ious", [])
        if not ious:
            continue
        n = len(ious)
        ys = [100 * sum(v >= x for v in ious) / n for x in xs]
        ls = next(styles[m["kind"]])
        ax.plot(xs, ys, color=FAMILY[m["kind"]], lw=1.6, ls=ls)
        handles.append(Line2D([], [], color=FAMILY[m["kind"]], lw=1.6, ls=ls, label=display(m["name"])))
    ax.set_xlabel("IoU with the matched ground-truth box")
    ax.set_ylabel("% of correct boxes at least this tight")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower left", handlelength=2.6)
    save(fig, "iou")


def qualitative(metrics: dict, n_rows: int = 3, seed: int = 3) -> None:
    """Ground truth next to the strongest detector and the strongest Claude run."""
    models = metrics["models"]
    best = {}
    for kind in ("detector", "claude"):
        cands = [m for m in models if m["kind"] == kind]
        if cands:
            best[kind] = max(cands, key=lambda m: m["coco"]["AP"])
    if len(best) < 2:
        return
    subset = load_subset()
    gt_by_img: dict[int, list] = {}
    for a in subset["annotations"]:
        if not a["iscrowd"]:
            gt_by_img.setdefault(a["image_id"], []).append(a["bbox"])
    preds = {}
    for kind, m in best.items():
        with open(PREDS / f"{m['name']}.json", encoding="utf-8") as f:
            thr = m["operating_point"]["threshold"]
            preds[kind] = {
                r["image_id"]: [d["bbox"] for d in r["detections"] if d["score"] >= thr]
                for r in json.load(f)["images"]
            }
    landscape = [
        im for im in subset["images"]
        if im["width"] > im["height"] and 4 <= len(gt_by_img.get(im["id"], [])) <= 10
        and all(im["id"] in p for p in preds.values())
    ]  # fmt: skip
    chosen = random.Random(seed).sample(landscape, min(n_rows, len(landscape)))

    cols = [
        ("Ground truth", GT_COLOR, lambda i: gt_by_img.get(i, [])),
        (display(best["detector"]["name"]), FAMILY["detector"], lambda i: preds["detector"][i]),
        (display(best["claude"]["name"]), FAMILY["claude"], lambda i: preds["claude"][i]),
    ]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(7.0, 1.72 * len(chosen)), squeeze=False)
    for r, im in enumerate(chosen):
        pic = Image.open(image_path(im)).convert("RGB")
        for c, (title, color, boxes) in enumerate(cols):
            ax = axes[r][c]
            ax.imshow(pic)
            for x, y, w, h in boxes(im["id"]):
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="white", linewidth=2.2))
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.2))
            ax.set_axis_off()
            if r == 0:
                ax.set_title(title, loc="left")
    fig.subplots_adjust(wspace=0.03, hspace=0.05)
    save(fig, "qualitative")


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def latex(metrics: dict) -> None:
    models = metrics["models"]
    lines = ["% Generated by `python -m cvd.report` from results/metrics.json. Do not edit."]

    def macro(name: str, value) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def thousands(n: int) -> str:
        return f"{n:,}".replace(",", "{,}")

    def ci(pair) -> str:
        return f"{{\\scriptsize[{pct(pair[0])}, {pct(pair[1])}]}}"

    def table(name: str, row) -> None:
        rows = []
        for i, m in enumerate(models):
            rows.append(row(m))
            if m["kind"] == "detector" and i + 1 < len(models) and models[i + 1]["kind"] == "claude":
                rows.append("\\midrule")
        lines.append(f"\\newcommand{{\\{name}}}{{%\n" + "\n".join(rows) + "}")

    macro("NImages", metrics["n_images"])
    macro("NBoxes", thousands(metrics["n_gt_boxes"]))
    macro("NBoot", thousands(metrics["bootstrap"]))
    macro("DetThr", metrics["detector_threshold"])

    def ranking(m: dict) -> str:
        c, cis = m["coco"], m.get("coco_ci", {})
        return (
            f"{display(m['name'])} & {pct(c['AP'])} {ci(cis['AP'])} & {pct(c['AP50'])} {ci(cis['AP50'])} & "
            f"{pct(c['AP75'])} {ci(cis['AP75'])} & {pct(c['AP_small'])} & {pct(c['AP_medium'])} & "
            f"{pct(c['AP_large'])} \\\\"
        )

    def operating(m: dict) -> str:
        o, b = m["operating_point"], m["best_f1_point"]
        rs = o["recall_by_size"]
        return (
            f"{display(m['name'])} & {o['boxes_per_image']:.1f} & {pct(o['precision'])} & {pct(o['recall'])} & "
            f"{pct(o['f1'])} {ci(o['f1_ci'])} & {pct(b['f1'])} {{\\scriptsize({b['threshold']:.2f})}} & "
            f"{pct(rs['small'])} / {pct(rs['medium'])} / {pct(rs['large'])} & "
            f"{o['mean_iou_tp']:.3f} & {pct(o['frac_tp_iou90'])} \\\\"
        )

    def cost(m: dict) -> str:
        lat, usd, params, tok = m["latency_s"], m.get("cost_per_1k_images_usd"), m["meta"].get("params"), m.get("tokens_per_image")
        params_s = f"{params / 1e6:.1f}M" if params else "--"
        tok_s = f"{tok['input']:.0f} / {tok['output']:.0f}" if tok else "--"
        usd_s = "--" if usd is None else f"{usd:.2f}"
        return (
            f"{display(m['name'])} & {params_s} & {lat['median']:.2f} & {lat['p90']:.2f} & {tok_s} & {usd_s} \\\\"
        )

    table("RankingRows", ranking)
    table("OperatingRows", operating)
    table("CostRows", cost)

    mirror_path = RESULTS / "metrics-mirror.json"
    if mirror_path.exists():
        with open(mirror_path, encoding="utf-8") as f:
            mm = json.load(f)
        macro("MirrorN", mm["n_images"])
        for m in mm["models"]:
            key = "Mirror" if m["meta"].get("mirror") else "Upright"
            macro(f"{key}AP", pct(m["coco"]["AP"]))
            macro(f"{key}F", pct(m["operating_point"]["f1"]))
            macro(f"{key}IoU", f"{m['operating_point']['mean_iou_tp']:.3f}")

    (PAPER / "generated.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    with open(RESULTS / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    models = metrics["models"]
    bar_panels(models, [("AP", "AP"), ("AP50", "AP50"), ("AP75", "AP75")], "ap", ci=True)
    bar_panels(
        models,
        [("AP_small", "AP, small objects"), ("AP_medium", "AP, medium objects"), ("AP_large", "AP, large objects")],
        "ap_by_size",
        ci=False,
    )
    tradeoff(models)
    iou_curves(models)
    qualitative(metrics)
    latex(metrics)
    print("figures ->", FIGS, "\ntables  ->", PAPER / "generated.tex")


if __name__ == "__main__":
    main()
