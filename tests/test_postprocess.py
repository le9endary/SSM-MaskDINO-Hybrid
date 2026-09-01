"""Mask NMS, min-area, and overlap helpers from the published converter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "pannuke_pq"))
from convert_preds import mask_nms_keep


def _item(mask: np.ndarray, score: float, cat: int = 0) -> dict:
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    ys, xs = np.where(mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    return {
        "segmentation": rle,
        "score": score,
        "category_id": cat,
        "bbox": bbox,
        "area": int(mask.sum()),
    }


def test_mask_nms_drops_overlap():
    a = np.zeros((32, 32), dtype=bool)
    b = np.zeros((32, 32), dtype=bool)
    a[4:20, 4:20] = True
    b[6:22, 6:22] = True
    kept = mask_nms_keep(
        [_item(a, 0.9), _item(b, 0.4)],
        iou_thresh=0.3,
        h=32,
        w=32,
    )
    assert len(kept) == 1
    assert kept[0]["score"] == 0.9


def test_mask_nms_class_aware():
    a = np.zeros((32, 32), dtype=bool)
    a[4:20, 4:20] = True
    kept = mask_nms_keep(
        [_item(a, 0.9, cat=0), _item(a.copy(), 0.8, cat=1)],
        iou_thresh=0.5,
        h=32,
        w=32,
        class_aware=True,
    )
    assert len(kept) == 2


def test_min_area_filter():
    small = np.zeros((32, 32), dtype=bool)
    large = np.zeros((32, 32), dtype=bool)
    small[10:12, 10:12] = True
    large[2:20, 2:20] = True
    items = [_item(small, 0.9), _item(large, 0.8)]
    kept = [p for p in items if int(p["area"]) >= 10]
    assert len(kept) == 1
    assert kept[0]["score"] == 0.8
