"""Shared paths and helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = DATA / "val2017"
SUBSET = DATA / "subset.json"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"

# Vision limits of the model's resolution tier (Claude 4.7 and later are on the
# high-resolution tier). An image inside both limits is processed unresized, so
# the coordinates Claude returns are pixels of the image that was sent.
HIGH_RES = {"max_edge": 2576, "max_tokens": 4784}
STANDARD = {"max_edge": 1568, "max_tokens": 1568}


def image_tokens(width: int, height: int) -> int:
    """Visual tokens an image costs: one per 28x28 patch."""
    return math.ceil(width / 28) * math.ceil(height / 28)


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """Size Claude resizes an image to before padding (reference algorithm from
    the Claude vision docs). Images inside the limits come back unchanged."""

    def fits(w: int, h: int) -> bool:
        return (
            math.ceil(w / 28) * 28 <= max_edge
            and math.ceil(h / 28) * 28 <= max_edge
            and image_tokens(w, h) <= max_tokens
        )

    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width  # lo always fits; hi never fits
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def load_subset() -> dict:
    with open(SUBSET, encoding="utf-8") as f:
        return json.load(f)


def category_maps(subset: dict) -> tuple[dict[str, int], list[int]]:
    """(name -> COCO category id, category ids in ascending order).

    The ascending-id list is the usual 80-class index order, so position i in it
    is class index i of a detector trained on COCO with contiguous labels."""
    cats = sorted(subset["categories"], key=lambda c: c["id"])
    return {c["name"]: c["id"] for c in cats}, [c["id"] for c in cats]


def image_path(image: dict) -> Path:
    return IMAGES / image["file_name"]


def write_preds(name: str, meta: dict, records: list[dict]) -> Path:
    """One predictions file per model: metadata plus one record per image."""
    PREDS.mkdir(parents=True, exist_ok=True)
    path = PREDS / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "images": records}, f)
    return path
