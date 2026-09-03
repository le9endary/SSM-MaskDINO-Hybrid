#!/usr/bin/env python3
"""Convert CellnucleiMSBench (.npz) to COCO instance segmentation for MaskDINO.

Each connected foreground component = one nucleus instance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.measure import find_contours

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from repo_paths import data_root, require_exists

OUTPUT = data_root() / "cellnuclei"
NPZ = Path.home() / ".medsegbench" / "cellnuclei_256.npz"

CATEGORIES = [{"id": 0, "name": "nucleus", "supercategory": "nucleus"}]
EXPECTED = {"train": 469, "val": 67, "test": 134}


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
    empty_images = 0
    nuclei_per_image: list[int] = []

    for idx in range(len(imgs)):
        arr = np.asarray(imgs[idx])
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1)
        else:
            rgb = arr

        lab = np.asarray(labels[idx])
        if lab.ndim == 3:
            lab = lab[..., 0]
        binary = lab > 0

        filename = f"{split}_{idx:04d}.png"
        Image.fromarray(rgb.astype(np.uint8)).save(img_dir / filename)

        h, w = rgb.shape[:2]
        images.append(
            {
                "id": img_id,
                "file_name": filename,
                "height": h,
                "width": w,
            }
        )

        if not binary.any():
            empty_images += 1
            nuclei_per_image.append(0)
        else:
            labeled, n_comp = ndimage.label(binary)
            nuclei_per_image.append(int(n_comp))
            for comp_id in range(1, n_comp + 1):
                inst = labeled == comp_id
                polygons = mask_to_polygon(inst)
                if not polygons:
                    continue
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": mask_to_bbox(inst),
                        "area": int(inst.sum()),
                        "segmentation": polygons,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        img_id += 1

    return images, annotations, img_id, ann_id, empty_images, nuclei_per_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, default=NPZ)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    npz_path = require_exists(
        args.npz,
        "Cellnuclei MedSegBench npz at ~/.medsegbench/cellnuclei_256.npz "
        "(pip install medsegbench && python -c "
        "\"from medsegbench import CellnucleiMSBench; CellnucleiMSBench('train', size=256, download=True)\")",
    )
    out = args.output_dir

    npz = np.load(npz_path)
    ann_dir = out / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    img_id = 0
    ann_id = 0
    stats = {}

    for split in ("train", "val", "test"):
        images, annotations, img_id, ann_id, empty, nuc_counts = convert_split(
            npz,
            split,
            out / "images" / split,
            img_id,
            ann_id,
        )
        payload = {
            "info": {"description": "CellnucleiMSBench 256px for MaskDINO"},
            "images": images,
            "annotations": annotations,
            "categories": CATEGORIES,
        }
        out_json = ann_dir / f"{split}.json"
        out_json.write_text(json.dumps(payload))
        stats[split] = {
            "images": len(images),
            "annotations": len(annotations),
            "empty_images": empty,
            "nuclei_per_image_mean": float(np.mean(nuc_counts)) if nuc_counts else 0.0,
            "nuclei_per_image_max": int(max(nuc_counts)) if nuc_counts else 0,
        }
        print(
            f"{split}: {stats[split]['images']} images, "
            f"{stats[split]['annotations']} instances, "
            f"mean_nuclei={stats[split]['nuclei_per_image_mean']:.1f}, "
            f"max_nuclei={stats[split]['nuclei_per_image_max']} -> {out_json}"
        )

    for split, n in EXPECTED.items():
        if stats[split]["images"] != n:
            raise SystemExit(f"Expected {n} {split} images, got {stats[split]['images']}")

    if stats["train"]["annotations"] == 0:
        raise SystemExit("No training instances — conversion failed")

    print(f"Done. Output: {out}")


if __name__ == "__main__":
    main()
