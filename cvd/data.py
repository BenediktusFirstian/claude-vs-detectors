"""Build the evaluation subset: a seeded random sample of COCO val2017.

    python -m cvd.data --n 500 --seed 0

Writes data/subset.json (COCO-format ground truth for the sampled images, without
segmentation masks) and downloads the sampled images into data/val2017/.
Only the validation annotation file is read out of the 241 MB annotation archive,
through HTTP range requests, so nothing close to the full archive is downloaded.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm import tqdm

from .common import DATA, IMAGES, SUBSET

ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_val2017.json"
IMG_URL = "http://images.cocodataset.org/val2017/{}"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, fetched in range requests."""

    def __init__(self, url: str, chunk: int = 4 << 20):
        self.url, self.chunk, self.pos = url, chunk, 0
        self.session = requests.Session()
        head = self.session.head(url, timeout=60)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])
        self.buf_start, self.buf = 0, b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        end = self.pos + n
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            last = min(max(end, self.pos + self.chunk), self.size) - 1
            r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{last}"}, timeout=300)
            if r.status_code != 206:
                raise OSError(f"server ignored the range request (HTTP {r.status_code})")
            self.buf_start, self.buf = self.pos, r.content
        out = self.buf[self.pos - self.buf_start : end - self.buf_start]
        self.pos = end
        return out


def load_val_annotations() -> dict:
    cache = DATA / "instances_val2017.json"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    print("Reading", ANN_MEMBER, "from the remote archive ...")
    with zipfile.ZipFile(HttpRangeFile(ANN_ZIP)) as z:
        raw = z.read(ANN_MEMBER)
    DATA.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(raw)
    return json.loads(raw)


def fetch_image(file_name: str) -> None:
    dest = IMAGES / file_name
    if dest.exists() and dest.stat().st_size > 0:
        return
    r = requests.get(IMG_URL.format(file_name), timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=500, help="number of images to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    full = load_val_annotations()
    ids = sorted(img["id"] for img in full["images"])
    chosen = set(random.Random(args.seed).sample(ids, args.n))

    images = sorted((i for i in full["images"] if i["id"] in chosen), key=lambda i: i["id"])
    keep = ("id", "image_id", "category_id", "bbox", "area", "iscrowd")
    annotations = [{k: a[k] for k in keep} for a in full["annotations"] if a["image_id"] in chosen]
    subset = {
        "info": {
            "description": f"Seeded random sample of COCO val2017 (n={args.n}, seed={args.seed}); "
            "segmentation masks removed.",
            "source": "https://cocodataset.org  (annotations: CC BY 4.0)",
            "n": args.n,
            "seed": args.seed,
        },
        "licenses": full.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": full["categories"],
    }
    with open(SUBSET, "w", encoding="utf-8") as f:
        json.dump(subset, f)
    print(f"{len(images)} images, {len(annotations)} annotations -> {SUBSET}")

    IMAGES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(tqdm(pool.map(fetch_image, [i["file_name"] for i in images]), total=len(images), desc="images"))


if __name__ == "__main__":
    main()
