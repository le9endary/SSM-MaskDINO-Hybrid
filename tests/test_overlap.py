"""Higher-score-wins overlap painting used by the published PanNuke converter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "pannuke_pq"))
from convert_preds import coco_to_masks


def _rle(mask: np.ndarray) -> dict:
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def test_higher_score_keeps_first_pixels(tmp_path):
    h = w = 16
    high = np.zeros((h, w), dtype=bool)
    low = np.zeros((h, w), dtype=bool)
    high[2:10, 2:10] = True
    low[6:14, 6:14] = True
    gt = {
        "images": [{"id": 0, "file_name": "0.png", "height": h, "width": w}],
        "annotations": [],
        "categories": [{"id": 0, "name": "Neoplastic"}],
    }
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps(gt))
    preds = [
        {
            "image_id": 0,
            "category_id": 0,
            "score": 0.9,
            "segmentation": _rle(high),
        },
        {
            "image_id": 0,
            "category_id": 0,
            "score": 0.2,
            "segmentation": _rle(low),
        },
    ]
    pred_path = tmp_path / "preds.json"
    pred_path.write_text(json.dumps(preds))
    out = tmp_path / "masks.npy"
    coco_to_masks(
        pred_path,
        gt_path,
        out,
        score_thresh=0.0,
        max_dets_per_image=10,
        overlap_policy="higher_score_wins",
        h=h,
        w=w,
        c=5,
    )
    masks = np.load(out)
    ch = masks[0, :, :, 0]
    # Overlap belongs to the higher-score instance (id 1).
    assert ch[4, 4] == 1
    assert ch[7, 7] == 1
    assert ch[12, 12] == 2
