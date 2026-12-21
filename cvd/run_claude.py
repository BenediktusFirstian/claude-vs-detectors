"""Ask a Claude model for COCO bounding boxes, one Messages API request per image.

    python -m cvd.run_claude claude-opus-5-5
    python -m cvd.run_claude claude-haiku-5-5 --workers 4

Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login`
profile). Each answered image is appended to a JSONL cache, so an interrupted
run resumes without paying for the same image twice.

No fallback model is configured on purpose: a request that another model
answered would contaminate the measurement. Refusals are recorded as failures.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic
from PIL import Image
from tqdm import tqdm

from .common import HIGH_RES, PREDS, category_maps, image_path, image_tokens, load_subset, resized_size, write_preds

# USD per million tokens (input, output), standard synchronous pricing.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
}

PROMPT = """Detect objects in this image. The image is {w} x {h} pixels.

Report every visible instance of these {n} object categories, and nothing else:
{names}

For each instance give the tightest axis-aligned bounding box in absolute pixel \
coordinates of this image: the origin (0, 0) is the top-left corner, x grows to the \
right and y grows downward; (x1, y1) is the box's top-left corner and (x2, y2) its \
bottom-right corner. Every instance gets its own box, including small, distant and \
partly hidden ones. For each box also give a confidence between 0 and 1 that an \
object of that category really is there. If none of the categories appear, return an \
empty list."""


def schema(names: list[str]) -> dict:
    box = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": names},
            "x1": {"type": "integer"},
            "y1": {"type": "integer"},
            "x2": {"type": "integer"},
            "y2": {"type": "integer"},
            "confidence": {"type": "number"},
        },
        "required": ["label", "x1", "y1", "x2", "y2", "confidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"detections": {"type": "array", "items": box}},
        "required": ["detections"],
        "additionalProperties": False,
    }


def encode(path, limits: dict, mirror: bool = False) -> tuple[str, int, int, int, int]:
    """(base64 JPEG, sent width, sent height, original width, original height).

    The file is sent byte-for-byte when it already fits the model's vision
    limits (every COCO image does); otherwise it is downscaled to exactly the
    size the API would resize it to, so returned pixels refer to what we sent."""
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        w0, h0 = im.size
        w, h = resized_size(w0, h0, **limits)
        if (w, h) != (w0, h0) or im.format != "JPEG" or mirror:
            out = im.convert("RGB")
            if (w, h) != (w0, h0):
                out = out.resize((w, h), Image.LANCZOS)
            if mirror:
                out = out.transpose(Image.FLIP_LEFT_RIGHT)
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=95)
            raw = buf.getvalue()
    return base64.standard_b64encode(raw).decode(), w, h, w0, h0


def detect(
    client, model: str, effort: str | None, im: dict, names: list[str], name_to_id: dict, mirror: bool = False
) -> dict:
    data, w, h, w0, h0 = encode(image_path(im), HIGH_RES, mirror)
    kwargs = {"output_config": {"format": {"type": "json_schema", "schema": schema(names)}}}
    if effort:
        kwargs["output_config"]["effort"] = effort
    rec = {"image_id": im["id"], "detections": [], "image_tokens": image_tokens(w, h)}
    t0 = time.perf_counter()
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=16000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                        {"type": "text", "text": PROMPT.format(w=w, h=h, n=len(names), names=", ".join(names))},
                    ],
                }
            ],
            **kwargs,
        )
    except anthropic.RateLimitError:
        raise  # still limited after the SDK's retries: stop, the cache makes the rerun cheap
    except anthropic.APIStatusError as e:
        rec.update(latency_s=time.perf_counter() - t0, error=f"{e.status_code}: {e.message}")
        return rec
    except anthropic.APIConnectionError as e:
        rec.update(latency_s=time.perf_counter() - t0, error=f"connection: {e}")
        return rec

    rec["latency_s"] = time.perf_counter() - t0
    rec["served_by"] = resp.model
    rec["stop_reason"] = resp.stop_reason
    rec["usage"] = {
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "cache_read_input_tokens": resp.usage.cache_read_input_tokens or 0,
        "cache_creation_input_tokens": resp.usage.cache_creation_input_tokens or 0,
    }
    if resp.stop_reason != "end_turn":
        rec["error"] = f"stop_reason={resp.stop_reason}"
        return rec
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        dets = json.loads(text)["detections"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        rec["error"] = f"unparseable output: {e}"
        return rec

    sx, sy = w0 / w, h0 / h  # 1.0 unless the image had to be downscaled
    for d in dets:
        if mirror:  # the model saw the left-right mirrored image: map its boxes back
            d["x1"], d["x2"] = w - d["x2"], w - d["x1"]
        x1, x2 = sorted((min(max(d["x1"], 0), w) * sx, min(max(d["x2"], 0), w) * sx))
        y1, y2 = sorted((min(max(d["y1"], 0), h) * sy, min(max(d["y2"], 0), h) * sy))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        rec["detections"].append(
            {
                "category_id": name_to_id[d["label"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": min(max(float(d["confidence"]), 0.0), 1.0),
            }
        )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("--effort", default=None, help="output_config.effort; omitted = the model's default")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (pilot run)")
    ap.add_argument("--tag", default="", help="suffix for the output name, e.g. an ablation label")
    ap.add_argument("--mirror", action="store_true", help="control: send each image mirrored left-right")
    args = ap.parse_args()

    subset = load_subset()
    name_to_id, _ = category_maps(subset)
    names = list(name_to_id)
    images = subset["images"][: args.limit] if args.limit else subset["images"]
    out_name = args.model + (f"-{args.effort}" if args.effort else "") + ("-mirror" if args.mirror else "")
    out_name += f"-{args.tag}" if args.tag else ""

    PREDS.mkdir(parents=True, exist_ok=True)
    cache = PREDS / f"{out_name}.jsonl"
    done: dict[int, dict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:  # failed images are retried on the next run
                done[r["image_id"]] = r
    todo = [im for im in images if im["id"] not in done]
    print(f"{out_name}: {len(done)} cached, {len(todo)} to request")

    client = anthropic.Anthropic(max_retries=5)
    lock = threading.Lock()

    def work(im: dict) -> dict:
        rec = detect(client, args.model, args.effort, im, names, name_to_id, args.mirror)
        with lock, open(cache, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(args.workers) as pool:
        for rec in tqdm(pool.map(work, todo), total=len(todo), desc=out_name):
            done[rec["image_id"]] = rec

    records = [done[im["id"]] for im in images if im["id"] in done]
    failed = [r for r in records if "error" in r]
    tin = sum(r["usage"]["input_tokens"] for r in records if "usage" in r)
    tout = sum(r["usage"]["output_tokens"] for r in records if "usage" in r)
    pin, pout = PRICES.get(args.model, (None, None))
    cost = None if pin is None else (tin * pin + tout * pout) / 1e6
    meta = {
        "name": out_name,
        "kind": "claude",
        "model": args.model,
        "effort": args.effort or "default",
        "workers": args.workers,
        "mirror": args.mirror,
        "ablation": bool(args.limit or args.mirror or args.tag),
        "price_per_mtok": {"input": pin, "output": pout},
        "input_tokens": tin,
        "output_tokens": tout,
        "cost_usd": cost,
        "failed": len(failed),
        "prompt": PROMPT,
    }
    print("wrote", write_preds(out_name, meta, records))
    print(f"images={len(records)} failed={len(failed)} input_tokens={tin} output_tokens={tout}", end="")
    print(f" cost=${cost:.2f}" if cost is not None else "")
    for r in failed[:5]:
        print("  failed", r["image_id"], r["error"])


if __name__ == "__main__":
    main()
