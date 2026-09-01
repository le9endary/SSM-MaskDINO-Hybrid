"""Fast fold-3 GT export from local COCO + parquet (no HF hub download)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_util

CLASS_NAMES = [
    "Neoplastic",
    "Inflammatory",
    "Connective",
    "Dead",
    "Epithelial",
]

# RationAI PanNuke tissue class names order (datasets feature typically).
# Fall back: parquet may store string already.
# RationAI/PanNuke ClassLabel names → PanNuke-metrics tissue_types strings
TISSUE_ID_TO_NAME = [
    "Adrenal Gland",
    "Bile Duct",
    "Bladder",
    "Breast",
    "Cervix",
    "Colon",
    "Esophagus",
    "Head & Neck",
    "Kidney",
    "Liver",
    "Lung",
    "Ovarian",
    "Pancreatic",
    "Prostate",
    "Skin",
    "Stomach",
    "Testis",
    "Thyroid",
    "Uterus",
]
TISSUE_NORMALIZE = {
    "Adrenal Gland": "Adrenal_gland",
    "Bile Duct": "Bile-duct",
    "Head & Neck": "HeadNeck",
}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-json", type=Path, default=Path("data/pannuke/annotations/test.json"))
    ap.add_argument(
        "--parquet",
        type=Path,
        default=Path(
            "data/pannuke_raw/datasets--RationAI--PanNuke/snapshots/"
            "1f498f7bd6a85ef5f204c592b41ac881eab61005/data/fold3-00000-of-00001.parquet"
        ),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/pannuke_fold3_audit_v1/gt_fold3"))
    args = ap.parse_args()

    with args.coco_json.open() as f:
        coco = json.load(f)
    images = sorted(coco["images"], key=lambda x: int(x["id"]))
    n = len(images)
    assert [im["id"] for im in images] == list(range(n))

    anns_by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    h = w = 256
    c = 5
    masks = np.zeros((n, h, w, c), dtype=np.uint16)
    counters = np.ones((n, c), dtype=np.uint32)

    for im in images:
        idx = int(im["id"])
        for a in anns_by_img.get(idx, []):
            cat = int(a["category_id"])
            if cat < 0 or cat >= c:
                raise ValueError(cat)
            m = _decode_seg(a, h, w)
            if not m.any():
                continue
            masks[idx, :, :, cat][m] = int(counters[idx, cat])
            counters[idx, cat] += 1

    df = pd.read_parquet(args.parquet)
    assert len(df) == n, (len(df), n)
    # tissue column
    col = "tissue" if "tissue" in df.columns else None
    if col is None:
        raise KeyError(f"No tissue column in parquet: {df.columns.tolist()}")

    types = []
    for i in range(n):
        t = df.iloc[i][col]
        if isinstance(t, (int, np.integer)):
            t = TISSUE_ID_TO_NAME[int(t)]
        else:
            t = str(t)
        t = TISSUE_NORMALIZE.get(t, t).replace(" ", "_")
        types.append(t)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "masks.npy", masks)
    np.save(args.out_dir / "types.npy", np.array(types, dtype="<U32"))
    meta = {
        "n": n,
        "classes": CLASS_NAMES,
        "tissue_counts": {k: int(v) for k, v in zip(*np.unique(types, return_counts=True))},
        "source_coco": str(args.coco_json),
        "source_parquet": str(args.parquet),
    }
    (args.out_dir / "gt_meta.json").write_text(json.dumps(meta, indent=2))
    print("Wrote", args.out_dir)
    print("tissue_counts", meta["tissue_counts"])
    for ch, name in enumerate(CLASS_NAMES):
        print(name, "images", int(np.any(masks[:, :, :, ch] > 0, axis=(1, 2)).sum()))


if __name__ == "__main__":
    main()
