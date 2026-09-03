#!/usr/bin/env python3
"""
Official CoNSeP evaluation (HoVer-Net protocol) on 14 full 1000² test tiles.

Inference: sliding-window 256² patches, step=164 (same as training/HoVer-Net).
Metrics (paper Table V / hover_net README):
  - DICE (binary), PQ, AJI
  - F1d (detection), F1e/F1i/F1s/F1m (per-class classification on matched pairs)

Also runs Detectron2 COCO eval on patch test set for AP supplementary table.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from hovernet_stats import (
    classification_f1,
    detection_f1,
    get_dice_1,
    get_fast_aji,
    get_fast_pq,
    remap_label,
)

PATCH = 256
STEP = 164
SCORE_THRESH = 0.3

# raw hover type (1-7) -> merged hover class id (1-4) for F1e/F1i/F1s/F1m
RAW_TO_HOVER = {1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 4, 7: 4}
HOVER_CLASS_NAMES = {1: "miscellaneous", 2: "inflammatory", 3: "epithelial", 4: "spindle"}
COCO_TO_HOVER = {0: 1, 1: 2, 2: 3, 3: 4}

def load_gt_tile(mat_path: Path):
    m = loadmat(mat_path)
    inst = m["inst_map"].astype(np.int32)
    types = m["inst_type"].ravel().astype(np.int32)
    type_map = np.zeros_like(inst, dtype=np.int32)
    for nid in range(1, int(inst.max()) + 1):
        if nid - 1 < len(types):
            type_map[inst == nid] = RAW_TO_HOVER.get(int(types[nid - 1]), 1)
    return inst, type_map


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter / union)


def merge_instances(instances, iou_thr=0.5):
    """Greedy merge overlapping patch predictions. instances: list of dict(mask, score, class_id)."""
    instances = sorted(instances, key=lambda x: -x["score"])
    kept = []
    for inst in instances:
        dup = False
        for k in kept:
            if mask_iou(inst["mask"], k["mask"]) > iou_thr:
                dup = True
                break
        if not dup:
            kept.append(inst)
    inst_map = np.zeros(instances[0]["mask"].shape, dtype=np.int32) if instances else None
    type_map = np.zeros_like(inst_map) if instances else None
    for idx, inst in enumerate(kept, start=1):
        inst_map[inst["mask"]] = idx
        type_map[inst["mask"]] = inst["class_id"]
    return inst_map, type_map, kept


def sliding_window_predict(predictor, image_bgr: np.ndarray, score_thresh: float):
    """Sliding-window inference. image_bgr must be OpenCV BGR (DefaultPredictor contract)."""
    h, w = image_bgr.shape[:2]
    instances = []
    raw_before_thresh = 0
    for y in range(0, h - PATCH + 1, STEP):
        for x in range(0, w - PATCH + 1, STEP):
            patch = image_bgr[y : y + PATCH, x : x + PATCH]
            outputs = predictor(patch)
            inst = outputs["instances"].to("cpu")
            if not inst.has("pred_masks"):
                continue
            scores = inst.scores.numpy() if inst.has("scores") else np.ones(len(inst))
            classes = inst.pred_classes.numpy() if inst.has("pred_classes") else np.zeros(len(inst), int)
            masks = inst.pred_masks.numpy()
            raw_before_thresh += len(scores)
            for si in range(len(scores)):
                if float(scores[si]) < score_thresh:
                    continue
                m = np.zeros((h, w), dtype=bool)
                m[y : y + PATCH, x : x + PATCH] = masks[si]
                if m.sum() < 10:
                    continue
                instances.append(
                    {
                        "mask": m,
                        "score": float(scores[si]),
                        "class_id": int(COCO_TO_HOVER.get(int(classes[si]), 1)),
                    }
                )
    inst_map, type_map, kept = merge_instances(instances)
    return inst_map, type_map, kept


def inst_map_from_gt(inst_map: np.ndarray, type_map: np.ndarray):
    return remap_label(inst_map), type_map


def evaluate_tile(gt_inst, gt_type, pred_inst, pred_type):
    gt_inst = remap_label(gt_inst)
    pred_inst = remap_label(pred_inst)
    dice = get_dice_1(gt_inst, pred_inst)
    aji = get_fast_aji(gt_inst, pred_inst)
    pq, pairing = get_fast_pq(gt_inst, pred_inst)
    paired_true, paired_pred, unpaired_true, unpaired_pred = pairing

    # types per instance id (1-indexed)
    def inst_types(inst_map, type_map):
        out = {}
        for nid in np.unique(inst_map):
            if nid == 0:
                continue
            vals = type_map[inst_map == nid]
            if len(vals):
                out[int(nid)] = int(np.bincount(vals).argmax())
        return out

    gt_types = inst_types(gt_inst, gt_type)
    pr_types = inst_types(pred_inst, pred_type)
    pt = np.array([gt_types.get(i, 0) for i in paired_true], dtype=np.int32)
    pp = np.array([pr_types.get(i, 0) for i in paired_pred], dtype=np.int32)
    ut = np.array([gt_types.get(i, 0) for i in unpaired_true], dtype=np.int32)
    up = np.array([pr_types.get(i, 0) for i in unpaired_pred], dtype=np.int32)

    f1d = detection_f1(paired_true, paired_pred, unpaired_true, unpaired_pred)
    f1_cls = {
        name: classification_f1(pt, pp, ut, up, tid)
        for tid, name in HOVER_CLASS_NAMES.items()
    }
    return {
        "dice": dice,
        "pq": float(pq),
        "aji": float(aji),
        "f1d": f1d,
        **{f"f1_{k[:4]}": v for k, v in f1_cls.items()},
        "f1_miscellaneous": f1_cls["miscellaneous"],
        "f1_inflammatory": f1_cls["inflammatory"],
        "f1_epithelial": f1_cls["epithelial"],
        "f1_spindle": f1_cls["spindle"],
    }


def run_hovernet_official(cfg, weights, raw_root: Path, output_dir: Path, score_thresh: float):
    import cv2
    from detectron2.engine import DefaultPredictor

    predictor = DefaultPredictor(cfg)
    test_img_dir = raw_root / "Test" / "Images"
    test_lab_dir = raw_root / "Test" / "Labels"
    per_tile = []
    for img_path in sorted(test_img_dir.glob("*.png")):
        mat_path = test_lab_dir / f"{img_path.stem}.mat"
        image_bgr = cv2.imread(str(img_path))  # BGR — required by DefaultPredictor when INPUT.FORMAT=RGB
        gt_inst, gt_type = load_gt_tile(mat_path)
        gt_n = int(gt_inst.max()) if gt_inst.max() > 0 else 0
        pred_inst, pred_type, n_inst = sliding_window_predict(predictor, image_bgr, score_thresh)
        if pred_inst is None:
            pred_inst = np.zeros_like(gt_inst)
            pred_type = np.zeros_like(gt_type)
        metrics = evaluate_tile(gt_inst, gt_type, pred_inst, pred_type)
        metrics["image"] = img_path.name
        metrics["n_pred"] = len(n_inst)
        metrics["n_gt"] = gt_n
        per_tile.append(metrics)
        print(f"  {img_path.name}: PQ={metrics['pq']:.4f} AJI={metrics['aji']:.4f} DICE={metrics['dice']:.4f} (pred={len(n_inst)} gt={gt_n})", flush=True)

    keys = ["dice", "pq", "aji", "f1d", "f1_miscellaneous", "f1_inflammatory", "f1_epithelial", "f1_spindle"]
    summary = {k: float(np.mean([t[k] for t in per_tile])) for k in keys}
    results = {
        "protocol": "HoVer-Net CoNSeP official (14 test tiles, 256² step=164 sliding window)",
        "score_thresh": score_thresh,
        "n_test_tiles": len(per_tile),
        "per_tile": per_tile,
        "summary": summary,
        "weights": str(weights),
    }
    out_json = output_dir / "official_hovernet_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    return results


def parse_coco_metrics(log_text: str, task: str = "segm") -> dict:
    pattern = rf"copypaste: Task: {task}\s*\n.*?copypaste: [^\n]+\n.*?copypaste: ([^\n]+)"
    m = re.search(pattern, log_text, re.DOTALL)
    if not m:
        return {}
    vals = m.group(1).strip().split(",")
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
    out = {}
    for i, name in enumerate(names):
        if i < len(vals) and vals[i].lower() != "nan":
            try:
                out[name] = float(vals[i])
            except ValueError:
                pass
    return out


def run_coco_eval(config: str, weights: Path, output_dir: Path, dataset_test: str, framework: str = "maskdino"):
    eval_out = output_dir / f"coco_eval_{dataset_test}"
    eval_out.mkdir(parents=True, exist_ok=True)
    if framework == "dimaskdino":
        train_net = SCRIPT_DIR.parent.parent / "DI-MaskDINO" / "train_net.py"
        cwd = str(train_net.parent)
    else:
        train_net = SCRIPT_DIR.parent / "train_net.py"
        cwd = str(SCRIPT_DIR.parent)
    cmd = [
        sys.executable,
        str(train_net),
        "--config-file",
        config,
        "--eval-only",
        "--num-gpus",
        "1",
        "MODEL.WEIGHTS",
        str(weights),
        "OUTPUT_DIR",
        str(eval_out),
        "DATASETS.TEST",
        f'("{dataset_test}",)',
    ]
    print("COCO eval:", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log = proc.stdout + proc.stderr
    (eval_out / "eval.log").write_text(log)
    if proc.returncode != 0:
        raise RuntimeError(f"COCO eval failed for {dataset_test}:\n{log[-4000:]}")
    return {
        "dataset": dataset_test,
        "bbox": parse_coco_metrics(log, "bbox"),
        "segm": parse_coco_metrics(log, "segm"),
        "log": str(eval_out / "eval.log"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path, help="CoNSeP/ with Train|Test")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--score-thresh", type=float, default=SCORE_THRESH)
    parser.add_argument("--skip-hovernet", action="store_true", help="Reuse prior HoVer-Net JSON on disk")
    parser.add_argument("--skip-coco", action="store_true")
    parser.add_argument(
        "--framework",
        choices=("maskdino", "dimaskdino"),
        default="maskdino",
        help="Which Detectron2 project package to load",
    )
    parser.add_argument(
        "--method-name",
        default="SSM-MaskDINO (MambaVision-T, F2–F5, BiMamba, DN off)",
    )
    args = parser.parse_args()

    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_cfg()
    add_deeplab_config(cfg)
    if args.framework == "dimaskdino":
        from dimaskdino import add_dimaskdino_config

        add_dimaskdino_config(cfg)
    else:
        from maskdino import add_maskdino_config

        add_maskdino_config(cfg)
    cfg.set_new_allowed(True)
    cfg.merge_from_file(args.config)
    cfg.MODEL.WEIGHTS = str(args.weights)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_thresh
    cfg.set_new_allowed(False)

    print("=" * 60, flush=True)
    print(f"CoNSeP OFFICIAL EVAL — {args.method_name}", flush=True)
    print("=" * 60, flush=True)
    hover_json = args.output_dir / "official_hovernet_results.json"
    if args.skip_hovernet and hover_json.exists():
        hover = json.loads(hover_json.read_text())
        print(f"Loaded existing HoVer-Net results from {hover_json}", flush=True)
    else:
        hover = run_hovernet_official(cfg, args.weights, args.raw_root, args.output_dir, args.score_thresh)

    coco_patches = {}
    coco_tiles = {}
    if not args.skip_coco:
        try:
            print("\nCOCO eval on patch test set...", flush=True)
            coco_patches = run_coco_eval(
                args.config, args.weights, args.output_dir, "consep_patches_test", framework=args.framework
            )

            print("\nCOCO eval on full-tile test set (1000²)...", flush=True)
            coco_tiles = run_coco_eval(
                args.config, args.weights, args.output_dir, "consep_test", framework=args.framework
            )
        except RuntimeError as exc:
            print(f"\nWARNING: COCO eval failed: {exc}", flush=True)

    table = {
        "method": args.method_name,
        "dataset": "CoNSeP official 27/14 split",
        "official_hovernet_14tiles": hover["summary"],
        "coco_patches_test": coco_patches,
        "coco_full_tiles_test": coco_tiles,
    }
    table_path = args.output_dir / "consep_results_table.json"
    table_path.write_text(json.dumps(table, indent=2))

    print("\n" + "=" * 60, flush=True)
    print("RESULTS TABLE (official HoVer-Net metrics, mean over 14 test tiles)", flush=True)
    print("=" * 60, flush=True)
    s = hover["summary"]
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| DICE   | {s['dice']:.4f} |")
    print(f"| PQ     | {s['pq']:.4f} |")
    print(f"| AJI    | {s['aji']:.4f} |")
    print(f"| F1d    | {s['f1d']:.4f} |")
    print(f"| F1e (epithelial)    | {s['f1_epithelial']:.4f} |")
    print(f"| F1i (inflammatory)  | {s['f1_inflammatory']:.4f} |")
    print(f"| F1s (spindle)       | {s['f1_spindle']:.4f} |")
    print(f"| F1m (miscellaneous) | {s['f1_miscellaneous']:.4f} |")
    if coco_patches.get("segm"):
        print(f"| segm AP (patches)   | {coco_patches['segm'].get('AP', 0):.2f} |")
    print(f"\nSaved: {table_path}", flush=True)


if __name__ == "__main__":
    main()
