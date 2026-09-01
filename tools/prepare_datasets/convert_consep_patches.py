#!/usr/bin/env python3
"""
Extract HoVer-Net-style 256² patches from official CoNSeP tiles → COCO.

Protocol (matches hover_net / MONAI pathology nuclei):
  - patch_size = 256
  - step_size  = 164  (overlap)
  - skip patches with zero nuclei
  - preserve official Train/Test split (27 / 14 tiles)
  - 4-class merge from convert_consep_official.py

Output:
  data/consep_patches/
    annotations/train.json
    annotations/test.json
    images/train/
    images/test/
    meta/patch_summary.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from repo_paths import data_root, require_exists
from convert_consep_official import (
    CATEGORIES,
    RAW_TO_COCO,
    mask_to_bbox,
    mask_to_polygon,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RAW = data_root() / "consep_raw" / "official" / "CoNSeP"
OUTPUT_DIR = data_root() / "consep_patches"

PATCH_SIZE = 256
STEP_SIZE = 164


def extract_patches(raw_split: Path, split_name: str, out_img_dir: Path, img_id_start: int, ann_id_start: int):
    img_src = raw_split / "Images"
    lab_src = raw_split / "Labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    class_counts = Counter()
    skipped_empty = 0
    total_grid = 0

    img_id = img_id_start
    ann_id = ann_id_start

    for img_path in sorted(img_src.glob("*.png")):
        lab_path = lab_src / f"{img_path.stem}.mat"
        mat = loadmat(lab_path)
        inst_map = mat["inst_map"].astype(np.int32)
        inst_type = mat["inst_type"].ravel().astype(np.int32)
        rgb = np.array(Image.open(img_path).convert("RGB"))
        h, w = inst_map.shape
        assert (h, w) == (1000, 1000)

        for y in range(0, h - PATCH_SIZE + 1, STEP_SIZE):
            for x in range(0, w - PATCH_SIZE + 1, STEP_SIZE):
                total_grid += 1
                patch_inst = inst_map[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                if not (patch_inst > 0).any():
                    skipped_empty += 1
                    continue

                patch_rgb = rgb[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                fname = f"{img_path.stem}_y{y}_x{x}.png"
                Image.fromarray(patch_rgb).save(out_img_dir / fname)

                images.append(
                    {
                        "id": img_id,
                        "file_name": fname,
                        "width": PATCH_SIZE,
                        "height": PATCH_SIZE,
                        "source_tile": img_path.name,
                        "patch_origin": [x, y],
                        "official_split": split_name,
                    }
                )

                present_ids = np.unique(patch_inst)
                present_ids = present_ids[present_ids > 0]
                for nid in present_ids:
                    raw_t = int(inst_type[nid - 1])
                    coco_cat = RAW_TO_COCO.get(raw_t)
                    if coco_cat is None:
                        continue
                    binary = patch_inst == nid
                    area = int(binary.sum())
                    if area == 0:
                        continue
                    seg = mask_to_polygon(binary)
                    if not seg:
                        continue
                    annotations.append(
                        {
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": coco_cat,
                            "bbox": mask_to_bbox(binary),
                            "area": area,
                            "segmentation": seg,
                            "iscrowd": 0,
                        }
                    )
                    class_counts[CATEGORIES[coco_cat]["name"]] += 1
                    ann_id += 1

                img_id += 1

    coco = {
        "info": {
            "description": "CoNSeP HoVer-Net 256² patches (step=164), 4-class merge",
            "patch_size": PATCH_SIZE,
            "step_size": STEP_SIZE,
        },
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }
    stats = {
        "split": split_name,
        "num_tiles": len(list(img_src.glob("*.png"))),
        "grid_positions": total_grid,
        "skipped_empty_patches": skipped_empty,
        "num_patch_images": len(images),
        "num_annotations": len(annotations),
        "class_counts": dict(class_counts),
        "mean_anns_per_patch": round(len(annotations) / max(len(images), 1), 1),
    }
    return coco, stats, img_id, ann_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    raw = args.raw_root
    out = args.output_dir
    ann_dir = out / "annotations"
    meta_dir = out / "meta"
    ann_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    require_exists(raw / "Train", "CoNSeP Train folder")
    require_exists(raw / "Test", "CoNSeP Test folder")

    print("Extracting TRAIN patches...")
    train_coco, train_stats, next_img, next_ann = extract_patches(
        raw / "Train", "train", out / "images" / "train", 0, 0
    )
    with open(ann_dir / "train.json", "w") as f:
        json.dump(train_coco, f)
    print(train_stats)

    print("Extracting TEST patches...")
    test_coco, test_stats, _, _ = extract_patches(
        raw / "Test", "test", out / "images" / "test", next_img, next_ann
    )
    with open(ann_dir / "test.json", "w") as f:
        json.dump(test_coco, f)
    print(test_stats)

    summary = {
        "protocol": {"patch_size": PATCH_SIZE, "step_size": STEP_SIZE, "filter_empty": True},
        "official_tile_split": {"train": 27, "test": 14},
        "train": train_stats,
        "test": test_stats,
    }
    with open(meta_dir / "patch_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done → {out}")


if __name__ == "__main__":
    main()
