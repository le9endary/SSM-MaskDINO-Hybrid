"""Official PanNuke PQ primitives (copied from TissueImageAnalytics/PanNuke-metrics).

Source: https://github.com/TissueImageAnalytics/PanNuke-metrics
(utils.py get_fast_pq / remap_label / binarize; averaging as in run.py)

Definitions (README + Gamper et al. 2020 arXiv:2003.10778):
  DQ = tp / (tp + 0.5*fp + 0.5*fn)
  SQ = mean IoU over matched pairs (IoU > 0.5)
  PQ = DQ * SQ
  bPQ = mean binary PQ across tissue types (all nuclei same class after binarize)
  mPQ = mean of per-tissue means of per-image nanmean over 5 class PQs
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# Prefer vendored official repo if present
_OFFICIAL = Path(__file__).resolve().parents[2] / "third_party" / "PanNuke-metrics"
if _OFFICIAL.is_dir() and str(_OFFICIAL) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL))

CLASS_NAMES = [
    "Neoplastic",  # channel 0  — PanNuke-metrics README index 0
    "Inflammatory",  # channel 1
    "Connective",  # channel 2
    "Dead",  # channel 3
    "Epithelial",  # channel 4  — README: "non-neoplastic epithelial"
]

TISSUE_TYPES = [
    "Adrenal_gland",
    "Bile-duct",
    "Bladder",
    "Breast",
    "Cervix",
    "Colon",
    "Esophagus",
    "HeadNeck",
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


def get_fast_pq(true, pred, match_iou=0.5):
    """Identical logic to PanNuke-metrics/utils.py and HoVer-Net compute_stats lineage."""
    assert match_iou >= 0.0
    true = np.copy(true)
    pred = np.copy(pred)
    true_id_list = list(np.unique(true))
    pred_id_list = list(np.unique(pred))

    true_masks = [None]
    for t in true_id_list[1:]:
        true_masks.append(np.array(true == t, np.uint8))

    pred_masks = [None]
    for p in pred_id_list[1:]:
        pred_masks.append(np.array(pred == p, np.uint8))

    pairwise_iou = np.zeros(
        [len(true_id_list) - 1, len(pred_id_list) - 1], dtype=np.float64
    )

    for true_id in true_id_list[1:]:
        t_mask = true_masks[true_id]
        pred_true_overlap = pred[t_mask > 0]
        for pred_id in list(np.unique(pred_true_overlap)):
            if pred_id == 0:
                continue
            p_mask = pred_masks[pred_id]
            total = (t_mask + p_mask).sum()
            inter = (t_mask * p_mask).sum()
            iou = inter / (total - inter)
            pairwise_iou[true_id - 1, pred_id - 1] = iou

    if match_iou >= 0.5:
        paired_iou = pairwise_iou[pairwise_iou > match_iou]
        pairwise_iou[pairwise_iou <= match_iou] = 0.0
        paired_true, paired_pred = np.nonzero(pairwise_iou)
        paired_iou = pairwise_iou[paired_true, paired_pred]
        paired_true = paired_true + 1
        paired_pred = paired_pred + 1
    else:
        paired_true, paired_pred = linear_sum_assignment(-pairwise_iou)
        paired_iou = pairwise_iou[paired_true, paired_pred]
        paired_true = list(paired_true[paired_iou > match_iou] + 1)
        paired_pred = list(paired_pred[paired_iou > match_iou] + 1)
        paired_iou = paired_iou[paired_iou > match_iou]

    unpaired_true = [idx for idx in true_id_list[1:] if idx not in paired_true]
    unpaired_pred = [idx for idx in pred_id_list[1:] if idx not in paired_pred]
    tp = len(paired_true)
    fp = len(unpaired_pred)
    fn = len(unpaired_true)
    dq = tp / (tp + 0.5 * fp + 0.5 * fn + 1.0e-6)
    sq = paired_iou.sum() / (tp + 1.0e-6) if tp > 0 else 0.0
    return [dq, sq, dq * sq], [paired_true, paired_pred, unpaired_true, unpaired_pred, tp, fp, fn]


def remap_label(pred, by_size=False):
    pred_id = list(np.unique(pred))
    if 0 in pred_id:
        pred_id.remove(0)
    if len(pred_id) == 0:
        return pred
    if by_size:
        pair_list = sorted(
            ((i, (pred == i).sum()) for i in pred_id), key=lambda x: x[1], reverse=True
        )
        pred_id = [p[0] for p in pair_list]
    new_pred = np.zeros(pred.shape, np.int32)
    for idx, inst_id in enumerate(pred_id):
        new_pred[pred == inst_id] = idx + 1
    return new_pred


def binarize(x):
    """PanNuke-metrics/utils.py: multi-channel (H,W,C) → single instance map."""
    out = np.zeros([x.shape[0], x.shape[1]], dtype=np.int32)
    count = 1
    for i in range(x.shape[2]):
        x_ch = x[:, :, i]
        for val in np.unique(x_ch):
            if val == 0:
                continue
            out[x_ch == val] = count
            count += 1
    return out
