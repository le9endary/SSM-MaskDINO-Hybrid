#!/usr/bin/env python3
"""Convert BusiMSBench (.npz) to COCO instance segmentation format for MaskDINO."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import find_contours

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from repo_paths import data_root, require_exists

OUTPUT = data_root() / "busi"
NPZ = Path.home() / ".medsegbench" / "busi_256.npz"

CATEGORIES = [{"id": 0, "name": "lesion", "supercategory": "lesion"}]


def mask_to_bbox(binary_mask: np.ndarray) -> list[int]:
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not rows.any():
        return [0, 0, 0, 0]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def mask_to_polygon(binary_mask: np.ndarray) -> list[list[float]]:
    contours = find_contours(binary_mask.astype(float), 0.5)
    polygons: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        poly_xy: list[float] = []
        for row, col in contour:
            poly_xy.extend([float(col), float(row)])
        if len(poly_xy) >= 6:
            polygons.append(poly_xy)
    return polygons


def convert_split(npz, split: str, img_dir: Path, start_img_id: int, start_ann_id: int):
    imgs = npz[f"{split}_images"]
    labels = npz[f"{split}_label"]
    img_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    img_id = start_img_id
    ann_id = start_ann_id

    for idx in range(len(imgs)):
        gray = np.asarray(imgs[idx])
        if gray.ndim == 3:
            gray = gray[..., 0]
        label = np.asarray(labels[idx])
        binary = label > 0

        filename = f"{split}_{idx:04d}.png"
        Image.fromarray(gray).convert("RGB").save(img_dir / filename)

        h, w = gray.shape[:2]
        images.append(
            {
                "id": img_id,
                "file_name": filename,
                "height": h,
                "width": w,
            }
        )

        if binary.any():
            polygons = mask_to_polygon(binary)
            if polygons:
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": mask_to_bbox(binary),
                        "area": int(binary.sum()),
                        "segmentation": polygons,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        img_id += 1

    return images, annotations, img_id, ann_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, default=NPZ)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    npz_path = require_exists(
        args.npz,
        "BUSI MedSegBench npz at ~/.medsegbench/busi_256.npz "
        "(pip install medsegbench && python -c "
        "\"from medsegbench import BusiMSBench; BusiMSBench('train', size=256, download=True)\")",
    )
    out = args.output_dir

    npz = np.load(npz_path)
    ann_dir = out / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    img_id = 0
    ann_id = 0
    stats = {}

    for split in ("train", "val", "test"):
        images, annotations, img_id, ann_id = convert_split(
            npz,
            split,
            out / "images" / split,
            img_id,
            ann_id,
        )
        payload = {
            "info": {"description": "BUSI (BusiMSBench 256px) for MaskDINO"},
            "images": images,
            "annotations": annotations,
            "categories": CATEGORIES,
        }
        out_json = ann_dir / f"{split}.json"
        out_json.write_text(json.dumps(payload))
        stats[split] = {"images": len(images), "annotations": len(annotations)}
        print(f"{split}: {stats[split]['images']} images, {stats[split]['annotations']} annotations -> {out_json}")

    expected = {"train": 452, "val": 64, "test": 131}
    for split, n in expected.items():
        if stats[split]["images"] != n:
            raise SystemExit(f"Expected {n} {split} images, got {stats[split]['images']}")

    print(f"Done. Output: {out}")


if __name__ == "__main__":
    main()
