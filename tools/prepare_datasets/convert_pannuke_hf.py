#!/usr/bin/env python3
"""
Convert PanNuke from HuggingFace parquet format to COCO instance segmentation format.

Expected output structure (matches register_pannuke.py):
  data/pannuke/
    annotations/train.json
    annotations/test.json
    images/train/  (PNG files)
    images/test/   (PNG files)

Split: fold1+fold2 = train (~5179 images), fold3 = test (2722 images)
"""

import json
import os
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from repo_paths import data_root, require_exists

PARQUET_DIR = data_root() / "pannuke_raw" / "datasets--RationAI--PanNuke" / "snapshots"
OUTPUT_DIR = data_root() / "pannuke"

CATEGORIES = [
    {"id": 0, "name": "Neoplastic"},
    {"id": 1, "name": "Inflammatory"},
    {"id": 2, "name": "Connective"},
    {"id": 3, "name": "Dead"},
    {"id": 4, "name": "Epithelial"},
]


def mask_to_rle(binary_mask):
    """Encode binary mask as COCO uncompressed RLE."""
    pixels = binary_mask.flatten(order='F')
    runs = []
    prev = 0
    count = 0
    for p in pixels:
        if p == prev:
            count += 1
        else:
            runs.append(count)
            count = 1
            prev = p
    runs.append(count)
    if pixels[0] == 1:
        runs = [0] + runs
    return {"counts": runs, "size": list(binary_mask.shape)}


def mask_to_bbox(binary_mask):
    """Get [x, y, width, height] bounding box from binary mask."""
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not rows.any():
        return [0, 0, 0, 0]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def mask_to_polygon(binary_mask):
    """Convert binary mask to COCO polygon format."""
    try:
        from skimage.measure import find_contours
        contours = find_contours(binary_mask, 0.5)
        if not contours:
            return []
        polygons = []
        for contour in contours:
            if len(contour) < 6:
                continue
            poly = contour.flatten().tolist()
            # find_contours returns (row, col), COCO wants (x, y)
            poly_xy = []
            for i in range(0, len(poly), 2):
                poly_xy.extend([poly[i+1], poly[i]])
            if len(poly_xy) >= 6:
                polygons.append(poly_xy)
        return polygons
    except ImportError:
        return []


def process_fold(parquet_path, split_name, img_dir, start_img_id=0, start_ann_id=0):
    """Process a single parquet fold and save images + annotations."""
    print(f"  Loading {parquet_path.name}...")
    df = pd.read_parquet(parquet_path)
    print(f"  {len(df)} images in this fold")

    os.makedirs(img_dir, exist_ok=True)

    images = []
    annotations = []
    img_id = start_img_id
    ann_id = start_ann_id

    for idx in range(len(df)):
        row = df.iloc[idx]

        # Save image as PNG
        img_bytes = row['image']['bytes']
        img = Image.open(BytesIO(img_bytes))
        filename = f"{img_id:06d}.png"
        img.save(img_dir / filename)

        h, w = img.size[1], img.size[0]
        images.append({
            "id": img_id,
            "file_name": filename,
            "height": h,
            "width": w,
        })

        # Process instance masks
        instance_masks = row['instances']
        categories = row['categories']

        for inst_idx, (mask_data, cat_id) in enumerate(zip(instance_masks, categories)):
            mask_bytes = mask_data['bytes']
            mask_img = Image.open(BytesIO(mask_bytes)).convert('L')
            binary_mask = np.array(mask_img) > 128

            if binary_mask.sum() == 0:
                continue

            bbox = mask_to_bbox(binary_mask)
            area = int(binary_mask.sum())

            segmentation = mask_to_polygon(binary_mask)
            if not segmentation:
                continue

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": int(cat_id),
                "bbox": bbox,
                "area": area,
                "segmentation": segmentation,
                "iscrowd": 0,
            })
            ann_id += 1

        img_id += 1

        if (idx + 1) % 500 == 0:
            print(f"    Processed {idx+1}/{len(df)} images, {ann_id - start_ann_id} annotations so far")

    print(f"  Done: {img_id - start_img_id} images, {ann_id - start_ann_id} annotations")
    return images, annotations, img_id, ann_id


def main():
    # Find snapshot directory
    require_exists(PARQUET_DIR, "PanNuke HuggingFace parquet snapshots")
    snapshot_dirs = list(PARQUET_DIR.iterdir())
    if not snapshot_dirs:
        raise FileNotFoundError(
            f"No snapshots found in {PARQUET_DIR}\n"
            "Set DATA_ROOT to your datasets directory. See README.md."
        )
    data_dir = snapshot_dirs[0] / "data"

    fold1_path = data_dir / "fold1-00000-of-00001.parquet"
    fold2_path = data_dir / "fold2-00000-of-00001.parquet"
    fold3_path = data_dir / "fold3-00000-of-00001.parquet"

    ann_dir = OUTPUT_DIR / "annotations"
    train_img_dir = OUTPUT_DIR / "images" / "train"
    test_img_dir = OUTPUT_DIR / "images" / "test"
    os.makedirs(ann_dir, exist_ok=True)

    # Train = fold1 + fold2
    print("Processing TRAIN (fold1 + fold2)...")
    train_images, train_annotations = [], []

    imgs, anns, next_img_id, next_ann_id = process_fold(
        fold1_path, "train", train_img_dir, start_img_id=0, start_ann_id=0
    )
    train_images.extend(imgs)
    train_annotations.extend(anns)

    imgs, anns, next_img_id, next_ann_id = process_fold(
        fold2_path, "train", train_img_dir, start_img_id=next_img_id, start_ann_id=next_ann_id
    )
    train_images.extend(imgs)
    train_annotations.extend(anns)

    train_coco = {
        "images": train_images,
        "annotations": train_annotations,
        "categories": CATEGORIES,
    }
    with open(ann_dir / "train.json", "w") as f:
        json.dump(train_coco, f)
    print(f"Saved train.json: {len(train_images)} images, {len(train_annotations)} annotations\n")

    # Test = fold3
    print("Processing TEST (fold3)...")
    test_images, test_annotations, _, _ = process_fold(
        fold3_path, "test", test_img_dir, start_img_id=0, start_ann_id=0
    )

    test_coco = {
        "images": test_images,
        "annotations": test_annotations,
        "categories": CATEGORIES,
    }
    with open(ann_dir / "test.json", "w") as f:
        json.dump(test_coco, f)
    print(f"Saved test.json: {len(test_images)} images, {len(test_annotations)} annotations")

    print(f"\nDone! Dataset ready at: {OUTPUT_DIR}")
    print(f"  {train_img_dir}: {len(train_images)} images")
    print(f"  {test_img_dir}: {len(test_images)} images")


if __name__ == "__main__":
    main()
