"""Export PanNuke GT instance maps + tissue types for a 3-fold test split JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

CLASS_NAMES = [
    "Neoplastic",
    "Inflammatory",
    "Connective",
    "Dead",
    "Epithelial",
]


def _decode_seg(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rles = mask_util.frPyObjects(seg, h, w)
        rle = mask_util.merge(rles)
    else:
        rle = seg
        if isinstance(rle.get("counts"), list):
            rle = mask_util.frPyObjects(rle, h, w)
    return mask_util.decode(rle).astype(bool)


def export_gt(test_json: Path, types_npy: Path, out_dir: Path) -> dict:
    with test_json.open() as f:
        coco = json.load(f)
    images = sorted(coco["images"], key=lambda x: int(x["id"]))
    n = len(images)
    ids = [int(im["id"]) for im in images]
    assert ids == list(range(n)), f"image ids not contiguous 0..{n - 1}"

    fold_rows = [int(im.get("fold_row", im["id"])) for im in images]
    types_all = np.load(types_npy, allow_pickle=True)
    types = np.asarray([str(types_all[r]) for r in fold_rows], dtype="<U32")

    h = int(images[0]["height"])
    w = int(images[0]["width"])
    masks = np.zeros((n, h, w, 5), dtype=np.uint16)
    counters = np.ones((n, 5), dtype=np.uint16)

    anns_by_img: dict[int, list] = {i: [] for i in range(n)}
    for ann in coco["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    for idx, im in enumerate(images):
        for ann in anns_by_img[int(im["id"])]:
            cat = int(ann["category_id"])
            if cat < 0 or cat > 4:
                continue
            m = _decode_seg(ann, h, w)
            if not m.any():
                continue
            masks[idx, :, :, cat][m] = int(counters[idx, cat])
            counters[idx, cat] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "masks.npy", masks)
    np.save(out_dir / "types.npy", types)
    meta = {
        "n": n,
        "classes": CLASS_NAMES,
        "test_json": str(test_json),
        "types_npy": str(types_npy),
        "official_fold": images[0].get("official_fold"),
        "tissue_counts": {
            str(k): int(v) for k, v in zip(*np.unique(types, return_counts=True))
        },
    }
    (out_dir / "gt_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-json", type=Path, required=True)
    ap.add_argument("--types-npy", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    meta = export_gt(args.test_json, args.types_npy, args.out_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
