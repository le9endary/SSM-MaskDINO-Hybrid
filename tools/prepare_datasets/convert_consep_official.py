#!/usr/bin/env python3
"""
Convert official CoNSeP (HoVer-Net) Train/Test tiles to COCO instance format.

Source layout (Warwick / HoVer-Net release):
  CoNSeP/Train/{Images,Labels}  — 27 tiles
  CoNSeP/Test/{Images,Labels}   — 14 tiles
  Labels are .mat with keys: inst_map, type_map, inst_type, inst_centroid

Class protocol (HoVer-Net paper / hover_net dataset.py):
  Raw type_map / inst_type values:
    1 = other
    2 = inflammatory
    3 = healthy epithelial
    4 = dysplastic/malignant epithelial
    5 = fibroblast
    6 = muscle
    7 = endothelial
  Merged 4 classes used in the paper:
    miscellaneous <- 1
    inflammatory  <- 2
    epithelial    <- 3 | 4
    spindle       <- 5 | 6 | 7

Output (matches register_medical.py):
  data/consep/
    annotations/train.json
    annotations/test.json
    images/train/
    images/test/
    meta/split_summary.json

COCO category_id is 0-indexed (Detectron2 requirement).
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

DEFAULT_RAW = data_root() / "consep_raw" / "official" / "CoNSeP"
OUTPUT_DIR = data_root() / "consep"

# Raw label -> COCO category id (HoVer-Net merge)
RAW_TO_COCO = {
    1: 0,  # miscellaneous / other
    2: 1,  # inflammatory
    3: 2,  # epithelial
    4: 2,  # epithelial
    5: 3,  # spindle
    6: 3,  # spindle
    7: 3,  # spindle
}

CATEGORIES = [
    {"id": 0, "name": "miscellaneous", "supercategory": "nucleus"},
    {"id": 1, "name": "inflammatory", "supercategory": "nucleus"},
    {"id": 2, "name": "epithelial", "supercategory": "nucleus"},
    {"id": 3, "name": "spindle", "supercategory": "nucleus"},
]


def mask_to_bbox(binary_mask: np.ndarray) -> list[int]:
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not rows.any():
        return [0, 0, 0, 0]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def mask_to_polygon(binary_mask: np.ndarray) -> list:
    try:
        from skimage.measure import find_contours
    except ImportError as e:
        raise ImportError("skimage is required for polygon conversion") from e

    contours = find_contours(binary_mask.astype(float), 0.5)
    polygons = []
    for contour in contours:
        if len(contour) < 3:
            continue
        poly_xy = []
        for row, col in contour:
            poly_xy.extend([float(col), float(row)])
        if len(poly_xy) >= 6:
            polygons.append(poly_xy)
    return polygons


def process_split(
    raw_split_dir: Path,
    split_name: str,
    out_img_dir: Path,
    img_id_start: int,
    ann_id_start: int,
):
    img_src = raw_split_dir / "Images"
    lab_src = raw_split_dir / "Labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    class_counts = Counter()
    skipped_empty = 0
    skipped_no_poly = 0
    skipped_bad_type = 0
    n_inst_raw = 0

    img_id = img_id_start
    ann_id = ann_id_start

    img_files = sorted(img_src.glob("*.png"), key=lambda p: p.name)
    assert img_files, f"No images in {img_src}"

    for img_path in img_files:
        lab_path = lab_src / f"{img_path.stem}.mat"
        if not lab_path.exists():
            raise FileNotFoundError(f"Missing label for {img_path.name}: {lab_path}")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        assert (w, h) == (1000, 1000), f"{img_path.name} size {w}x{h}, expected 1000x1000"

        # Keep official filenames; copy into split-specific folder
        filename = img_path.name
        dest = out_img_dir / filename
        if not dest.exists() or dest.stat().st_size != img_path.stat().st_size:
            shutil.copy2(img_path, dest)

        images.append(
            {
                "id": img_id,
                "file_name": filename,
                "width": w,
                "height": h,
                "official_split": split_name,
            }
        )

        mat = loadmat(lab_path)
        inst_map = mat["inst_map"].astype(np.int32)
        inst_type = mat["inst_type"].ravel().astype(np.int32)
        n_inst_raw += int(inst_type.shape[0])

        max_id = int(inst_map.max())
        if max_id != len(inst_type):
            # Still process by intersecting IDs; warn via counts later
            pass

        for nid in range(1, max_id + 1):
            if nid - 1 >= len(inst_type):
                skipped_bad_type += 1
                continue
            raw_t = int(inst_type[nid - 1])
            coco_cat = RAW_TO_COCO.get(raw_t)
            if coco_cat is None:
                skipped_bad_type += 1
                continue

            binary = inst_map == nid
            area = int(binary.sum())
            if area == 0:
                skipped_empty += 1
                continue

            seg = mask_to_polygon(binary)
            if not seg:
                skipped_no_poly += 1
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
            "description": "CoNSeP official HoVer-Net Train/Test split (4-class merge)",
            "version": "1.0",
            "year": 2019,
            "contributor": "Warwick TIA / HoVer-Net",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }

    stats = {
        "split": split_name,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_instances_in_mat": n_inst_raw,
        "class_counts": dict(class_counts),
        "skipped_empty": skipped_empty,
        "skipped_no_polygon": skipped_no_poly,
        "skipped_bad_type": skipped_bad_type,
    }
    return coco, stats, img_id, ann_id


def main():
    parser = argparse.ArgumentParser(description="Convert official CoNSeP to COCO")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    raw = args.raw_root
    out = args.output_dir
    ann_dir = out / "annotations"
    meta_dir = out / "meta"
    ann_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    train_dir = require_exists(raw / "Train", "CoNSeP Train folder")
    test_dir = require_exists(raw / "Test", "CoNSeP Test folder")

    n_train = len(list((train_dir / "Images").glob("*.png")))
    n_test = len(list((test_dir / "Images").glob("*.png")))
    assert n_train == 27, f"Official CoNSeP train must be 27 images, got {n_train}"
    assert n_test == 14, f"Official CoNSeP test must be 14 images, got {n_test}"

    print(f"Raw root: {raw}")
    print(f"Official split OK: train={n_train}, test={n_test}")

    print("\nProcessing TRAIN...")
    train_coco, train_stats, next_img, next_ann = process_split(
        train_dir, "train", out / "images" / "train", 0, 0
    )
    with open(ann_dir / "train.json", "w") as f:
        json.dump(train_coco, f)
    print(f"  {train_stats}")

    print("\nProcessing TEST...")
    test_coco, test_stats, _, _ = process_split(
        test_dir, "test", out / "images" / "test", next_img, next_ann
    )
    with open(ann_dir / "test.json", "w") as f:
        json.dump(test_coco, f)
    print(f"  {test_stats}")

    summary = {
        "source": "official CoNSeP (HoVer-Net), mirrored via Kaggle karthikperupogu/consep",
        "official_split": {"train": 27, "test": 14},
        "protocol": {
            "image_size": [1000, 1000],
            "raw_classes": {
                "1": "other",
                "2": "inflammatory",
                "3": "healthy epithelial",
                "4": "dysplastic/malignant epithelial",
                "5": "fibroblast",
                "6": "muscle",
                "7": "endothelial",
            },
            "merged_classes_coco_0indexed": {
                "0": "miscellaneous <- raw 1",
                "1": "inflammatory <- raw 2",
                "2": "epithelial <- raw 3|4",
                "3": "spindle <- raw 5|6|7",
            },
            "reference": "Graham et al., MedIA 2019; hover_net dataset.py __CoNSeP.load_ann",
        },
        "train": train_stats,
        "test": test_stats,
        "categories": CATEGORIES,
    }
    with open(meta_dir / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone → {out}")
    print(
        f"  Train: {train_stats['num_images']} imgs, {train_stats['num_annotations']} anns"
    )
    print(
        f"  Test:  {test_stats['num_images']} imgs, {test_stats['num_annotations']} anns"
    )


if __name__ == "__main__":
    main()
