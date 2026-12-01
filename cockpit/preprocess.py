"""校验并索引原图，生成可复现的数据划分。"""
import csv
import hashlib
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image
from .datasets import CELEBA, FER, PINS, ROOT, main as check_counts

DATASETS = {"fer2013": FER, "pins": PINS, "celeba-hq": CELEBA}
FIELDS = ["dataset", "sample_id", "label", "width", "height", "mode",
          "pixel_sha256", "split", "pilot"]


def inspect(path):
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        digest = hashlib.sha256(f"{width}x{height}:".encode())
        digest.update(rgb.tobytes())
        return width, height, image.mode, digest.hexdigest()


def index_dataset(name, root):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, (w, h, mode, digest) in zip(files, pool.map(inspect, files)):
            rel = path.relative_to(root)
            split = "gallery" if name == "pins" else rel.parts[0]
            rows.append(dict(dataset=name, sample_id=rel.as_posix(), label=path.parent.name,
                             width=w, height=h, mode=mode, pixel_sha256=digest, split=split, pilot=0))
    groups = defaultdict(list)
    for row in rows:
        groups[row["pixel_sha256"]].append(row)
    for group in groups.values():
        if len({r["label"] for r in group}) > 1:
            for row in group:
                row["split"] = "exclude_label_conflict"
        else:
            group.sort(key=lambda r: (r["split"] == "train", r["sample_id"]))
            for row in group[1:]:
                row["split"] = "exclude_duplicate"

    by_label = defaultdict(list)
    for row in rows:
        if row["split"] in {"gallery", "train"}:
            by_label[row["label"]].append(row)
    for items in by_label.values():
        items.sort(key=lambda r: hashlib.sha256(("cockpit-v1/" + r["sample_id"]).encode()).digest())
        if name == "fer2013":
            val = items[:max(1, len(items) // 10)]
            for row in val:
                row["split"] = "val"
            for row in val[:20]:
                row["pilot"] = 1
        elif name == "pins":
            size = max(1, len(items) // 5)
            for row in items[:size]:
                row["split"] = "test"
            for row in items[size:2 * size]:
                row["split"] = "dev"
            items[size]["pilot"] = 1
    return rows


def main():
    if check_counts():
        raise SystemExit("原始文件数与指定版本不同")
    folder = ROOT / "manifests"
    folder.mkdir(exist_ok=True)
    for name, root in DATASETS.items():
        rows = index_dataset(name, root)
        with NamedTemporaryFile(mode="w", dir=folder, delete=False, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(f.name, folder / (name + ".csv"))
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
