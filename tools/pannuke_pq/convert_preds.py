"""Convert COCO instance predictions → PanNuke multi-channel instance maps.

CRITICAL (audit findings vs MaskDINO/tools/run_all_mpq_evals.py):
  1. category_id is 0..4 in this repo's COCO (Neoplastic=0). Old code treated
     cats as 1..5 and dropped Neoplastic, shifting all classes left by 1.
  2. image_id is contiguous 0..N-1. Old code used index = image_id - 1, which
     misaligned every image (and put image 0 into the last GT slot).
  3. Overlaps within a class channel: paint high-score first; do NOT let later
     lower-score detections overwrite (old sorted high→low then overwrite).

Citations:
  Channel order: TissueImageAnalytics/PanNuke-metrics README
  Matching IoU 0.5: same repo utils.get_fast_pq / HoVer-Net compute_stats lineage
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

from pq_core import CLASS_NAMES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import data_root


def load_image_index(coco_json: Path) -> dict[int, int]:
    with coco_json.open() as f:
        coco = json.load(f)
    images = sorted(coco["images"], key=lambda x: int(x["id"]))
    ids = [int(im["id"]) for im in images]
    assert ids == list(range(len(ids))), "Expect contiguous image_ids 0..N-1"
    # FIXED: identity map (NOT id-1)
    return {iid: iid for iid in ids}


def decode_rle(seg, h=256, w=256) -> np.ndarray:
    if seg is None:
        return np.zeros((h, w), dtype=bool)
    if isinstance(seg, list):
        rles = mask_util.frPyObjects(seg, h, w)
        rle = mask_util.merge(rles)
    else:
        rle = seg
        if isinstance(rle.get("counts"), list):
            rle = mask_util.frPyObjects(rle, h, w)
    m = mask_util.decode(rle)
    if m.ndim == 3:
        m = m[:, :, 0]
    return m.astype(bool)


def _to_rle(seg, h=256, w=256):
    if seg is None:
        return mask_util.encode(np.asfortranarray(np.zeros((h, w), dtype=np.uint8)))
    if isinstance(seg, list):
        rles = mask_util.frPyObjects(seg, h, w)
        return mask_util.merge(rles)
    rle = dict(seg)
    if isinstance(rle.get("counts"), list):
        rle = mask_util.frPyObjects(rle, h, w)
    return rle


def mask_nms_keep(
    preds: list[dict],
    *,
    iou_thresh: float,
    h: int = 256,
    w: int = 256,
    class_aware: bool = True,
) -> list[dict]:
    """Greedy mask-IoU NMS. preds must already be sorted high→low score."""
    if iou_thresh <= 0.0 or len(preds) <= 1:
        return preds
    keep: list[dict] = []
    keep_rles: list = []
    keep_cats: list[int] = []
    for p in preds:
        rle = _to_rle(p.get("segmentation"), h, w)
        cat = int(p["category_id"])
        suppress = False
        for kr, kc in zip(keep_rles, keep_cats):
            if class_aware and kc != cat:
                continue
            ious = mask_util.iou([rle], [kr], [0])
            if float(ious[0, 0]) >= iou_thresh:
                suppress = True
                break
        if not suppress:
            keep.append(p)
            keep_rles.append(rle)
            keep_cats.append(cat)
    return keep


def coco_to_masks(
    coco_pred_path: Path,
    coco_gt_json: Path,
    out_masks_path: Path,
    *,
    score_thresh: float = 0.0,
    max_dets_per_image: int | None = 100,
    class_id_mode: str = "zero_based",
    overlap_policy: str = "higher_score_wins",
    mask_nms_iou: float = 0.0,
    min_area: int = 0,
    h: int = 256,
    w: int = 256,
    c: int = 5,
) -> dict:
    """
    class_id_mode:
      - 'zero_based': cat in {0..4}, channel = cat  (CORRECT for this repo)
      - 'one_based_legacy': cat in {1..5}, channel = cat-1  (OLD BUGGY path)
    overlap_policy:
      - 'higher_score_wins': paint only empty pixels (after sorting high→low)
      - 'later_overwrite': legacy run_all_mpq_evals behavior
    mask_nms_iou:
      - >0: class-aware greedy mask-IoU NMS before painting
    min_area:
      - drop instances with < min_area pixels
    """
    id_map = load_image_index(coco_gt_json)
    n = len(id_map)
    out_masks_path.parent.mkdir(parents=True, exist_ok=True)
    pred_mm = np.zeros((n, h, w, c), dtype=np.uint16)
    counters = np.ones((n, c), dtype=np.uint32)

    with coco_pred_path.open() as f:
        all_preds = json.load(f)

    by_image: dict[int, list] = {}
    skipped_cat = 0
    skipped_area = 0
    suppressed_nms = 0
    kept = 0
    for p in all_preds:
        by_image.setdefault(int(p["image_id"]), []).append(p)

    for iid, preds in by_image.items():
        if iid not in id_map:
            continue
        idx = id_map[iid]
        preds = sorted(preds, key=lambda x: float(x.get("score", 0.0)), reverse=True)
        # Score filter first (before top-K / NMS)
        preds = [p for p in preds if float(p.get("score", 1.0)) >= score_thresh]
        if max_dets_per_image is not None:
            preds = preds[:max_dets_per_image]
        before_nms = len(preds)
        if mask_nms_iou > 0.0:
            preds = mask_nms_keep(preds, iou_thresh=mask_nms_iou, h=h, w=w)
        suppressed_nms += before_nms - len(preds)
        for p in preds:
            cat = int(p["category_id"])
            if class_id_mode == "zero_based":
                if cat < 0 or cat >= c:
                    skipped_cat += 1
                    continue
                ch = cat
            elif class_id_mode == "one_based_legacy":
                if cat < 1 or cat > c:
                    skipped_cat += 1
                    continue
                ch = cat - 1
            else:
                raise ValueError(class_id_mode)
            mask = decode_rle(p.get("segmentation"), h, w)
            area = int(mask.sum())
            if area == 0:
                continue
            if min_area > 0 and area < min_area:
                skipped_area += 1
                continue
            inst_id = int(counters[idx, ch])
            if inst_id > 65535:
                inst_id = 65535
            if overlap_policy == "higher_score_wins":
                paint = mask & (pred_mm[idx, :, :, ch] == 0)
            elif overlap_policy == "later_overwrite":
                paint = mask
            else:
                raise ValueError(overlap_policy)
            if not paint.any():
                continue
            pred_mm[idx, :, :, ch][paint] = inst_id
            counters[idx, ch] += 1
            kept += 1

    np.save(out_masks_path, pred_mm)
    stats = {
        "n_images": n,
        "kept_instances": kept,
        "skipped_category": skipped_cat,
        "skipped_area": skipped_area,
        "suppressed_nms": suppressed_nms,
        "score_thresh": score_thresh,
        "mask_nms_iou": mask_nms_iou,
        "min_area": min_area,
        "max_dets_per_image": max_dets_per_image,
        "class_id_mode": class_id_mode,
        "overlap_policy": overlap_policy,
        "channel_names": CLASS_NAMES,
        "out_masks": str(out_masks_path),
    }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument(
        "--coco-gt",
        type=Path,
        default=data_root() / "pannuke" / "annotations" / "test.json",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--score-thresh", type=float, default=0.0)
    ap.add_argument("--max-dets", type=int, default=100)
    ap.add_argument(
        "--class-id-mode",
        choices=["zero_based", "one_based_legacy"],
        default="zero_based",
    )
    ap.add_argument(
        "--overlap-policy",
        choices=["higher_score_wins", "later_overwrite"],
        default="higher_score_wins",
    )
    ap.add_argument("--mask-nms-iou", type=float, default=0.0)
    ap.add_argument("--min-area", type=int, default=0)
    args = ap.parse_args()
    stats = coco_to_masks(
        args.preds,
        args.coco_gt,
        args.out,
        score_thresh=args.score_thresh,
        max_dets_per_image=args.max_dets,
        class_id_mode=args.class_id_mode,
        overlap_policy=args.overlap_policy,
        mask_nms_iou=args.mask_nms_iou,
        min_area=args.min_area,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
