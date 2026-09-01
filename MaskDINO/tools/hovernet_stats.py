"""HoVer-Net official segmentation metrics (vqdang/hover_net metrics/stats_utils.py)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def remap_label(pred, by_size=False):
    pred_id = list(np.unique(pred))
    if 0 in pred_id:
        pred_id.remove(0)
    if len(pred_id) == 0:
        return pred
    if by_size:
        pred_id = sorted(pred_id, key=lambda i: (pred == i).sum(), reverse=True)
    new_pred = np.zeros(pred.shape, np.int32)
    for idx, inst_id in enumerate(pred_id):
        new_pred[pred == inst_id] = idx + 1
    return new_pred


def get_fast_aji(true, pred):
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
    pairwise_inter = np.zeros([len(true_id_list) - 1, len(pred_id_list) - 1], dtype=np.float64)
    pairwise_union = np.zeros([len(true_id_list) - 1, len(pred_id_list) - 1], dtype=np.float64)
    for true_id in true_id_list[1:]:
        t_mask = true_masks[true_id]
        for pred_id in np.unique(pred[t_mask > 0]):
            if pred_id == 0:
                continue
            p_mask = pred_masks[pred_id]
            total = (t_mask + p_mask).sum()
            inter = (t_mask * p_mask).sum()
            pairwise_inter[true_id - 1, pred_id - 1] = inter
            pairwise_union[true_id - 1, pred_id - 1] = total - inter
    pairwise_iou = pairwise_inter / (pairwise_union + 1.0e-6)
    paired_pred = np.argmax(pairwise_iou, axis=1)
    pairwise_iou = np.max(pairwise_iou, axis=1)
    paired_true = np.nonzero(pairwise_iou > 0.0)[0]
    paired_pred = paired_pred[paired_true]
    overall_inter = pairwise_inter[paired_true, paired_pred].sum()
    overall_union = pairwise_union[paired_true, paired_pred].sum()
    paired_true = list(paired_true + 1)
    paired_pred = list(paired_pred + 1)
    for true_id in [i for i in true_id_list[1:] if i not in paired_true]:
        overall_union += true_masks[true_id].sum()
    for pred_id in [i for i in pred_id_list[1:] if i not in paired_pred]:
        overall_union += pred_masks[pred_id].sum()
    return float(overall_inter / overall_union) if overall_union else 0.0


def get_fast_pq(true, pred, match_iou=0.5):
    true = np.copy(true)
    pred = np.copy(pred)
    true_id_list = list(np.unique(true))
    pred_id_list = list(np.unique(pred))
    true_masks = [None] + [np.array(true == t, np.uint8) for t in true_id_list[1:]]
    pred_masks = [None] + [np.array(pred == p, np.uint8) for p in pred_id_list[1:]]
    pairwise_iou = np.zeros([len(true_id_list) - 1, len(pred_id_list) - 1], dtype=np.float64)
    for true_id in true_id_list[1:]:
        t_mask = true_masks[true_id]
        for pred_id in np.unique(pred[t_mask > 0]):
            if pred_id == 0:
                continue
            p_mask = pred_masks[pred_id]
            total = (t_mask + p_mask).sum()
            inter = (t_mask * p_mask).sum()
            pairwise_iou[true_id - 1, pred_id - 1] = inter / (total - inter)
    if match_iou >= 0.5:
        paired_iou = pairwise_iou[pairwise_iou > match_iou]
        pairwise_iou[pairwise_iou <= match_iou] = 0.0
        paired_true, paired_pred = np.nonzero(pairwise_iou)
        paired_iou = pairwise_iou[paired_true, paired_pred]
        paired_true = list(paired_true + 1)
        paired_pred = list(paired_pred + 1)
    else:
        paired_true, paired_pred = linear_sum_assignment(-pairwise_iou)
        paired_iou = pairwise_iou[paired_true, paired_pred]
        paired_true = list(paired_true[paired_iou > match_iou] + 1)
        paired_pred = list(paired_pred[paired_iou > match_iou] + 1)
        paired_iou = paired_iou[paired_iou > match_iou]
    unpaired_true = [i for i in true_id_list[1:] if i not in paired_true]
    unpaired_pred = [i for i in pred_id_list[1:] if i not in paired_pred]
    tp = len(paired_true)
    fp = len(unpaired_pred)
    fn = len(unpaired_true)
    dq = tp / (tp + 0.5 * fp + 0.5 * fn + 1e-6)
    sq = paired_iou.sum() / (tp + 1e-6)
    return dq * sq, [paired_true, paired_pred, unpaired_true, unpaired_pred]


def get_dice_1(true, pred):
    true = np.copy(true)
    pred = np.copy(pred)
    true[true > 0] = 1
    pred[pred > 0] = 1
    inter = (true * pred).sum()
    denom = true.sum() + pred.sum()
    return float(2.0 * inter / denom) if denom else 0.0


def detection_f1(paired_true, paired_pred, unpaired_true, unpaired_pred):
    tp = len(paired_pred)
    fp = len(unpaired_pred)
    fn = len(unpaired_true)
    return float(2 * tp / (2 * tp + fp + fn + 1e-6))


def classification_f1(paired_true_types, paired_pred_types, unpaired_true_types, unpaired_pred_types, type_id):
    """HoVer-Net per-class F1 on matched instances (type_id is 1-indexed hover class)."""
    tp = int(np.sum((paired_true_types == type_id) & (paired_pred_types == type_id)))
    fp = int(np.sum((paired_true_types != type_id) & (paired_pred_types == type_id))) + int(
        np.sum(unpaired_pred_types == type_id)
    )
    fn = int(np.sum((paired_true_types == type_id) & (paired_pred_types != type_id))) + int(
        np.sum(unpaired_true_types == type_id)
    )
    return float(2 * tp / (2 * tp + fp + fn + 1e-6))
