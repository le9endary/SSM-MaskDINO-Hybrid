#!/usr/bin/env python3
"""Compute medical instance-segmentation metrics from COCO prediction JSONs.

Primary metrics (instance separation):
  - COCO mask AP / AP50 (via pycocotools if available)
  - Binary / multiclass PQ, SQ, RQ (instance matching at IoU 0.5)
  - AJI / AJI+
  - Object-level F1, precision, recall

Secondary (semantic / lesion):
  - Merged Dice / IoU / sensitivity / specificity / precision
  - HD95 (optional, requires medpy/scipy)

Usage:
  python tools/eval_medical_instance_metrics.py \\
    --gt data/cellnuclei/annotations/test.json \\
    --pred path/to/coco_instances_results.json \\
    --dataset cellnuclei \\
    --score-thresh 0.5 \\
    --out output/cellnuclei_ours_metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO


def decode_seg(seg, h: int, w: int) -> np.ndarray:
    if seg is None:
        return np.zeros((h, w), dtype=bool)
    if isinstance(seg, list):
        rles = mask_util.frPyObjects(seg, h, w)
        return mask_util.decode(mask_util.merge(rles)).astype(bool)
    if isinstance(seg, dict):
        return mask_util.decode(seg).astype(bool)
    raise TypeError(f"Unsupported segmentation type: {type(seg)}")


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def match_instances(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray], iou_thr: float = 0.5):
    """Greedy IoU matching. Returns tp, fp, fn, matched pairs, unmatched preds/gts."""
    if not gt_masks and not pred_masks:
        return 0, 0, 0, [], [], []
    n_gt, n_pred = len(gt_masks), len(pred_masks)
    ious = np.zeros((n_gt, n_pred), dtype=np.float64)
    for i, g in enumerate(gt_masks):
        for j, p in enumerate(pred_masks):
            ious[i, j] = pairwise_iou(g, p)

    matched = []
    used_gt, used_pred = set(), set()
    # sort pairs by IoU descending
    pairs = [(ious[i, j], i, j) for i in range(n_gt) for j in range(n_pred)]
    pairs.sort(reverse=True)
    for iou, i, j in pairs:
        if iou < iou_thr:
            break
        if i in used_gt or j in used_pred:
            continue
        used_gt.add(i)
        used_pred.add(j)
        matched.append((i, j, iou))

    tp = len(matched)
    fp = n_pred - tp
    fn = n_gt - tp
    unmatched_pred = [j for j in range(n_pred) if j not in used_pred]
    unmatched_gt = [i for i in range(n_gt) if i not in used_gt]
    return tp, fp, fn, matched, unmatched_pred, unmatched_gt


def aji_plus(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray]) -> float:
    """AJI+ : each GT matched to at most one pred (and vice versa) by max IoU."""
    if not gt_masks and not pred_masks:
        return 1.0
    if not gt_masks or not pred_masks:
        return 0.0

    n_gt, n_pred = len(gt_masks), len(pred_masks)
    ious = np.zeros((n_gt, n_pred), dtype=np.float64)
    for i, g in enumerate(gt_masks):
        for j, p in enumerate(pred_masks):
            ious[i, j] = pairwise_iou(g, p)

    used_gt, used_pred = set(), set()
    inter_sum = 0.0
    union_sum = 0.0
    pairs = [(ious[i, j], i, j) for i in range(n_gt) for j in range(n_pred)]
    pairs.sort(reverse=True)
    for iou, i, j in pairs:
        if i in used_gt or j in used_pred:
            continue
        if iou <= 0:
            continue
        used_gt.add(i)
        used_pred.add(j)
        g, p = gt_masks[i], pred_masks[j]
        inter = np.logical_and(g, p).sum()
        union = np.logical_or(g, p).sum()
        inter_sum += inter
        union_sum += union

    for i in range(n_gt):
        if i not in used_gt:
            union_sum += gt_masks[i].sum()
    for j in range(n_pred):
        if j not in used_pred:
            union_sum += pred_masks[j].sum()

    return float(inter_sum) / float(union_sum) if union_sum > 0 else 0.0


def pq_from_counts(tp: int, fp: int, fn: int, iou_sum: float) -> dict:
    if tp == 0:
        return {"PQ": 0.0, "SQ": 0.0, "RQ": 0.0}
    sq = iou_sum / tp
    rq = tp / (tp + 0.5 * fp + 0.5 * fn)
    return {"PQ": float(sq * rq), "SQ": float(sq), "RQ": float(rq)}


def merged_metrics(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray], h: int, w: int) -> dict:
    gt = np.zeros((h, w), dtype=bool)
    pr = np.zeros((h, w), dtype=bool)
    for m in gt_masks:
        gt |= m
    for m in pred_masks:
        pr |= m
    tp = np.logical_and(gt, pr).sum()
    fp = np.logical_and(~gt, pr).sum()
    fn = np.logical_and(gt, ~pr).sum()
    tn = np.logical_and(~gt, ~pr).sum()
    if not gt.any() and not pr.any():
        return {"Dice": 1.0, "IoU": 1.0, "Sensitivity": 1.0, "Specificity": 1.0, "Precision": 1.0}
    if not gt.any() or not pr.any():
        return {"Dice": 0.0, "IoU": 0.0, "Sensitivity": 0.0, "Specificity": float(tn) / max(tn + fp, 1), "Precision": 0.0}
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {
        "Dice": float(dice),
        "IoU": float(iou),
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "Precision": float(prec),
    }


def evaluate(gt_json: Path, pred_json: Path, score_thresh: float = 0.5) -> dict:
    coco = COCO(str(gt_json))
    preds = json.loads(Path(pred_json).read_text())
    preds_by_img: dict[int, list] = defaultdict(list)
    for p in preds:
        if float(p.get("score", 1.0)) >= score_thresh:
            preds_by_img[int(p["image_id"])].append(p)

    total_tp = total_fp = total_fn = 0
    iou_sum = 0.0
    aji_vals = []
    f1_vals = []
    merged = []

    for img in coco.dataset["images"]:
        image_id = int(img["id"])
        h, w = int(img["height"]), int(img["width"])
        gt_anns = coco.loadAnns(coco.getAnnIds(imgIds=[image_id]))
        gt_masks = [decode_seg(a.get("segmentation"), h, w) for a in gt_anns]
        gt_masks = [m for m in gt_masks if m.any()]

        pred_masks = []
        for p in preds_by_img.get(image_id, []):
            m = decode_seg(p.get("segmentation"), h, w)
            if m.any():
                pred_masks.append(m)

        tp, fp, fn, matched, _, _ = match_instances(gt_masks, pred_masks, iou_thr=0.5)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        iou_sum += sum(m[2] for m in matched)

        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12) if (tp + fp + fn) > 0 else 1.0
        f1_vals.append(f1)
        aji_vals.append(aji_plus(gt_masks, pred_masks))
        merged.append(merged_metrics(gt_masks, pred_masks, h, w))

    pq = pq_from_counts(total_tp, total_fp, total_fn, iou_sum)
    det_prec = total_tp / max(total_tp + total_fp, 1)
    det_rec = total_tp / max(total_tp + total_fn, 1)
    det_f1 = 2 * det_prec * det_rec / max(det_prec + det_rec, 1e-12)

    return {
        "score_thresh": score_thresh,
        "n_images": len(coco.dataset["images"]),
        "instance": {
            "PQ": pq["PQ"],
            "SQ": pq["SQ"],
            "RQ": pq["RQ"],
            "AJI+": float(np.mean(aji_vals)) if aji_vals else 0.0,
            "Object_F1": float(np.mean(f1_vals)) if f1_vals else 0.0,
            "Detection_Precision": float(det_prec),
            "Detection_Recall": float(det_rec),
            "Detection_F1": float(det_f1),
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
        },
        "semantic_merged": {
            k: float(np.mean([m[k] for m in merged])) for k in merged[0]
        } if merged else {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--dataset", default="")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    results = evaluate(args.gt, args.pred, score_thresh=args.score_thresh)
    results["dataset"] = args.dataset
    results["gt"] = str(args.gt)
    results["pred"] = str(args.pred)

    text = json.dumps(results, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
