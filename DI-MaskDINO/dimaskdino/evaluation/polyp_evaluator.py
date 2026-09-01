"""
PolypEvaluator — per-image binary Dice / IoU / Precision / Recall.

Evaluation protocol (matches PolypSegTrack paper and standard polyp benchmarks):

  For every image:
    1. Merge ALL predicted instance masks (score >= threshold) into one binary map P.
    2. Merge ALL ground-truth masks from the COCO JSON into one binary map G.
    3. Per-image metrics:
         Dice  = 2|P∩G| / (|P| + |G|)
         IoU   = |P∩G| / |P∪G|
         Prec  = |P∩G| / max(|P|, 1)
         Rec   = |P∩G| / max(|G|, 1)
       Edge cases:
         - Both P=0 and G=0 → all metrics = 1.0
         - Only one empty    → all metrics = 0.0
  Report the mean over all images.

GT is loaded from the COCO JSON (same as COCOEvaluator) because the test
DatasetMapper removes annotations from the input dict.
"""

import logging
import itertools
import numpy as np
from collections import OrderedDict
from typing import List, Optional

import torch
import pycocotools.mask as mask_util
from pycocotools.coco import COCO

from detectron2.evaluation.evaluator import DatasetEvaluator
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager

logger = logging.getLogger(__name__)


class PolypEvaluator(DatasetEvaluator):
    """
    Binary Dice / IoU / Precision / Recall evaluator for polyp segmentation.
    Matches the evaluation protocol of PolypSegTrack, PraNet, and other
    standard polyp segmentation benchmarks.
    """

    def __init__(
        self,
        dataset_name: str,
        score_threshold: float = 0.5,
        output_dir: Optional[str] = None,
    ):
        self._dataset_name  = dataset_name
        self._score_thresh  = score_threshold
        self._output_dir    = output_dir
        self._cpu_device    = torch.device("cpu")
        self._logger        = logging.getLogger(__name__)

        meta = MetadataCatalog.get(dataset_name)
        json_file = PathManager.get_local_path(meta.json_file)
        with PathManager.open(json_file, "r") as f:
            import json
            self._coco_gt = COCO()
            self._coco_gt.dataset = json.load(f)
            self._coco_gt.createIndex()

    def reset(self):
        self._per_image_scores: List[dict] = []

    def process(self, inputs, outputs):
        """
        inputs  : list of dataset dicts from the dataloader (image + metadata)
        outputs : list of model output dicts (each has 'instances' Instances)
        """
        for inp, out in zip(inputs, outputs):
            image_id = inp["image_id"]
            height   = inp["height"]
            width    = inp["width"]

            # ---------- Ground-truth binary map (from COCO JSON) ---------------
            gt_ann_ids = self._coco_gt.getAnnIds(imgIds=[image_id])
            gt_anns    = self._coco_gt.loadAnns(gt_ann_ids)
            gt_bin     = np.zeros((height, width), dtype=bool)
            for ann in gt_anns:
                seg = ann.get("segmentation", None)
                if seg is None:
                    continue
                if isinstance(seg, list):
                    # polygon format
                    rle = mask_util.frPyObjects(seg, height, width)
                    bm  = mask_util.decode(mask_util.merge(rle)).astype(bool)
                elif isinstance(seg, dict):
                    bm = mask_util.decode(seg).astype(bool)
                else:
                    continue
                gt_bin |= bm

            # ---------- Prediction binary map ----------------------------------
            pred_instances = out["instances"].to(self._cpu_device)
            pred_bin = np.zeros((height, width), dtype=bool)
            if len(pred_instances) > 0:
                scores = pred_instances.scores.numpy()
                keep   = scores >= self._score_thresh
                if keep.sum() > 0:
                    pred_masks = pred_instances.pred_masks[keep]  # (N, H, W) bool
                    pred_bin   = pred_masks.numpy().any(axis=0)

            # ---------- Per-image metrics --------------------------------------
            metrics = self._compute_metrics(pred_bin, gt_bin)
            metrics["image_id"] = image_id
            self._per_image_scores.append(metrics)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def evaluate(self):
        all_scores = comm.gather(self._per_image_scores, dst=0)
        if not comm.is_main_process():
            return {}

        merged = list(itertools.chain(*all_scores))
        if not merged:
            self._logger.warning("PolypEvaluator: no images evaluated.")
            return {}

        dice_list = [s["dice"] for s in merged]
        iou_list  = [s["iou"]  for s in merged]
        prec_list = [s["prec"] for s in merged]
        rec_list  = [s["rec"]  for s in merged]

        results = OrderedDict()
        results["polyp"] = {
            "Dice":      float(np.mean(dice_list)) * 100,
            "IoU":       float(np.mean(iou_list))  * 100,
            "Precision": float(np.mean(prec_list)) * 100,
            "Recall":    float(np.mean(rec_list))  * 100,
            "N_images":  len(merged),
        }

        self._logger.info(
            f"[PolypEvaluator] {self._dataset_name}: "
            f"Dice={results['polyp']['Dice']:.1f}  "
            f"IoU={results['polyp']['IoU']:.1f}  "
            f"Prec={results['polyp']['Precision']:.1f}  "
            f"Rec={results['polyp']['Recall']:.1f}  "
            f"(N={results['polyp']['N_images']})"
        )
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
        """Compute binary Dice, IoU, Precision, Recall between two bool arrays."""
        pred = pred.astype(bool)
        gt   = gt.astype(bool)

        p_sum = int(pred.sum())
        g_sum = int(gt.sum())

        if p_sum == 0 and g_sum == 0:
            return {"dice": 1.0, "iou": 1.0, "prec": 1.0, "rec": 1.0}
        if p_sum == 0 or g_sum == 0:
            return {"dice": 0.0, "iou": 0.0, "prec": 0.0, "rec": 0.0}

        inter = int((pred & gt).sum())
        union = int((pred | gt).sum())

        dice = 2.0 * inter / (p_sum + g_sum)
        iou  = inter / union if union > 0 else 0.0
        prec = inter / p_sum
        rec  = inter / g_sum

        return {"dice": float(dice), "iou": float(iou), "prec": float(prec), "rec": float(rec)}
