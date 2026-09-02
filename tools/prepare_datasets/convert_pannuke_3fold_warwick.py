#!/usr/bin/env python3
"""Build Warwick / LKCell-style PanNuke 3-fold COCO layout for Mask DINO.

Output:
  data/pannuke_3fold/
    protocol.json
    images/fold{1,2,3}/{000000..}.png
    annotations/split_{a,b,c}/{train,val,test}.json
    meta/fold{1,2,3}_types.npy   # tissue strings for PQ (parquet row order)

Usage:
  python data/convert_pannuke_3fold_warwick.py
  python data/convert_pannuke_3fold_warwick.py --epochs 100  # only embeds schedule hints
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from repo_paths import data_root, require_exists
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "pannuke_pq"))
from protocol import (  # noqa: E402
    BATCH_SIZE,
    DEFAULT_EPOCHS,
    OFFICIAL_FOLDS,
    SPLITS,
    lr_steps,
    max_iter,
)

PARQUET_DIR = data_root() / "pannuke_raw" / "datasets--RationAI--PanNuke" / "snapshots"
OUTPUT_DIR = data_root() / "pannuke_3fold"

CATEGORIES = [
    {"id": 0, "name": "Neoplastic"},
    {"id": 1, "name": "Inflammatory"},
    {"id": 2, "name": "Connective"},
    {"id": 3, "name": "Dead"},
    {"id": 4, "name": "Epithelial"},
]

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


def mask_to_bbox(binary_mask):
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not rows.any():
        return [0, 0, 0, 0]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def mask_to_polygon(binary_mask):
    from skimage.measure import find_contours

    contours = find_contours(binary_mask, 0.5)
    polygons = []
    for contour in contours:
        if len(contour) < 6:
            continue
        poly = contour.flatten().tolist()
        poly_xy = []
        for i in range(0, len(poly), 2):
            poly_xy.extend([poly[i + 1], poly[i]])
        if len(poly_xy) >= 6:
            polygons.append(poly_xy)
    return polygons


def resolve_parquet(fold: str) -> Path:
    require_exists(PARQUET_DIR, "PanNuke HuggingFace parquet snapshots")
    snaps = sorted(PARQUET_DIR.iterdir())
    if not snaps:
        raise FileNotFoundError(
            f"No snapshots found in {PARQUET_DIR}\n"
            "Set DATA_ROOT to your datasets directory. See README.md."
        )
    # Prefer known snapshot if present
    for s in snaps:
        p = s / "data" / f"{fold}-00000-of-00001.parquet"
        if p.exists():
            return p
    raise FileNotFoundError(f"No parquet for {fold}")


def normalize_tissue(tid: int) -> str:
    name = TISSUE_ID_TO_NAME[int(tid)]
    return TISSUE_NORMALIZE.get(name, name)


def export_official_fold(fold: str, img_dir: Path, meta_dir: Path) -> dict:
    """Write PNGs + per-fold annotation list + tissue types (parquet order)."""
    pq = resolve_parquet(fold)
    print(f"Export {fold} from {pq}")
    df = pd.read_parquet(pq)
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    tissues = []
    ann_id = 0
    for idx in range(len(df)):
        row = df.iloc[idx]
        img = Image.open(BytesIO(row["image"]["bytes"]))
        filename = f"{idx:06d}.png"
        out_path = img_dir / filename
        if not out_path.exists():
            img.save(out_path)
        h, w = img.size[1], img.size[0]
        # Contiguous ids WITHIN a fold only; remapped later per split role
        images.append(
            {
                "id": idx,
                "file_name": f"{fold}/{filename}",
                "height": h,
                "width": w,
                "official_fold": fold,
                "fold_row": idx,
            }
        )
        tissues.append(normalize_tissue(int(row["tissue"])))

        for mask_data, cat_id in zip(row["instances"], row["categories"]):
            mask_img = Image.open(BytesIO(mask_data["bytes"])).convert("L")
            binary_mask = np.array(mask_img) > 128
            if binary_mask.sum() == 0:
                continue
            bbox = mask_to_bbox(binary_mask)
            area = int(binary_mask.sum())
            segmentation = mask_to_polygon(binary_mask)
            if not segmentation:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": int(cat_id),
                    "bbox": bbox,
                    "area": area,
                    "segmentation": segmentation,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        if (idx + 1) % 500 == 0:
            print(f"  {fold}: {idx+1}/{len(df)}")

    types_path = meta_dir / f"{fold}_types.npy"
    np.save(types_path, np.asarray(tissues, dtype=object))
    fold_coco = {
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
        "n_images": len(images),
        "n_annotations": len(annotations),
        "types_npy": str(types_path.relative_to(OUTPUT_DIR)),
    }
    with open(meta_dir / f"{fold}_coco.json", "w") as f:
        json.dump(
            {
                "images": images,
                "annotations": annotations,
                "categories": CATEGORIES,
            },
            f,
        )
    print(f"  {fold}: {len(images)} images, {len(annotations)} anns")
    return fold_coco


def remap_role(fold_coco: dict, role: str) -> tuple[list, list]:
    """Renumber image/ann ids to contiguous 0..N-1 for one role JSON."""
    id_map = {}
    images = []
    for new_id, im in enumerate(sorted(fold_coco["images"], key=lambda x: int(x["id"]))):
        id_map[int(im["id"])] = new_id
        images.append(
            {
                "id": new_id,
                "file_name": im["file_name"],
                "height": im["height"],
                "width": im["width"],
                "official_fold": im["official_fold"],
                "fold_row": im["fold_row"],
            }
        )
    anns = []
    for i, ann in enumerate(fold_coco["annotations"]):
        oid = int(ann["image_id"])
        if oid not in id_map:
            continue
        a = dict(ann)
        a["id"] = i
        a["image_id"] = id_map[oid]
        anns.append(a)
    return images, anns


def write_split(split_id: str, fold_store: dict[str, dict], epochs: int):
    roles = SPLITS[split_id]
    out_ann = OUTPUT_DIR / "annotations" / f"split_{split_id}"
    out_ann.mkdir(parents=True, exist_ok=True)
    summary = {"split_id": split_id, "roles": roles, "counts": {}}
    for role, fold in roles.items():
        images, anns = remap_role(fold_store[fold], role)
        coco = {"images": images, "annotations": anns, "categories": CATEGORIES}
        path = out_ann / f"{role}.json"
        with path.open("w") as f:
            json.dump(coco, f)
        n = len(images)
        summary["counts"][role] = {
            "official_fold": fold,
            "n_images": n,
            "n_annotations": len(anns),
            "json": str(path.relative_to(OUTPUT_DIR)),
        }
        if role == "train":
            mi = max_iter(n, epochs=epochs, batch=BATCH_SIZE)
            s0, s1 = lr_steps(mi)
            summary["schedule"] = {
                "epochs": epochs,
                "batch": BATCH_SIZE,
                "MAX_ITER": mi,
                "STEPS": [s0, s1],
                "iters_per_epoch": math.ceil(n / BATCH_SIZE),
            }
        print(
            f"split_{split_id}/{role}.json ← {fold}: "
            f"{n} imgs, {len(anns)} anns"
        )
    with (out_ann / "split_meta.json").open("w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument(
        "--skip-images-if-exists",
        action="store_true",
        help="Reuse existing PNGs under images/fold* (still rebuild JSONs).",
    )
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_root = OUTPUT_DIR / "images"
    meta_dir = OUTPUT_DIR / "meta"
    fold_store = {}
    for fold in OFFICIAL_FOLDS:
        # Always rebuild JSON; PNGs skipped inside export if exist
        fold_store[fold] = export_official_fold(fold, img_root / fold, meta_dir)

    split_summaries = {}
    for sid in SPLITS:
        split_summaries[sid] = write_split(sid, fold_store, epochs=args.epochs)

    protocol = {
        "name": "pannuke_3fold_warwick_lkcell",
        "source": "LKCell config.yaml train=[0] val=[1] test=[2] + 3-way rotation",
        "paper": "arXiv:2407.18054 Table 2 / §4.1",
        "official_folds": list(OFFICIAL_FOLDS),
        "splits": SPLITS,
        "epochs": args.epochs,
        "batch": BATCH_SIZE,
        "checkpoint_policy": "latest",
        "pq": "tissue-mean mPQ/bPQ via PanNuke-metrics / tools/pannuke_pq_audit",
        "split_summaries": split_summaries,
        "note": (
            "Train uses ONE official fold only (not train-2). "
            "Mid-train Detectron TEST should be VAL, never the hold-out test for ckpt pick."
        ),
    }
    with (OUTPUT_DIR / "protocol.json").open("w") as f:
        json.dump(protocol, f, indent=2)

    print("\n=== PANNUKE THREE-FOLD PROTOCOL ===")
    for sid, s in SPLITS.items():
        sch = split_summaries[sid]["schedule"]
        print(
            f"  split {sid}: train={s['train']} val={s['val']} test={s['test']}  "
            f"MAX_ITER={sch['MAX_ITER']} (~{args.epochs}ep)"
        )
    print(f"Wrote {OUTPUT_DIR / 'protocol.json'}")


if __name__ == "__main__":
    main()
