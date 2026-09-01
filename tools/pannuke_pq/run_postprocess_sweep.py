#!/usr/bin/env python3
"""Score thresh + mask-IoU NMS + min-area sweep on saved Mask DINO preds.

Hypotheses:
  A: mask-IoU NMS cuts duplicate-query FPs → higher mPQ (esp. at low thr)
  B: min-area removes junk blobs → modest mPQ gain
  C: thr+NMS can beat thr-only peak (~0.468)
  D: even best combo stays below LKCell-L 0.508 without HV heads

Usage:
  python tools/pannuke_pq/run_postprocess_sweep.py \\
    --preds coco_instances_results.json \\
    --gt-dir gt_fold3 \\
    --out-root outputs/pannuke_postprocess_sweep

This is an optional diagnostic. Do not select paper PQ numbers on the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from convert_preds import coco_to_masks
from evaluate_pq import evaluate

_LKCELL_L_MPQ = 0.5080
_LKCELL_L_BPQ = 0.6847


# Focused grid (not full factorial): baselines + NMS + area around known thr peak
CONFIGS = [
    # baselines (thr only)
    {"score_thresh": 0.0, "mask_nms_iou": 0.0, "min_area": 0},
    {"score_thresh": 0.2, "mask_nms_iou": 0.0, "min_area": 0},
    {"score_thresh": 0.3, "mask_nms_iou": 0.0, "min_area": 0},
    {"score_thresh": 0.5, "mask_nms_iou": 0.0, "min_area": 0},
    # NMS at low/mid thr
    {"score_thresh": 0.0, "mask_nms_iou": 0.5, "min_area": 0},
    {"score_thresh": 0.0, "mask_nms_iou": 0.7, "min_area": 0},
    {"score_thresh": 0.15, "mask_nms_iou": 0.5, "min_area": 0},
    {"score_thresh": 0.2, "mask_nms_iou": 0.5, "min_area": 0},
    {"score_thresh": 0.2, "mask_nms_iou": 0.7, "min_area": 0},
    {"score_thresh": 0.25, "mask_nms_iou": 0.5, "min_area": 0},
    {"score_thresh": 0.25, "mask_nms_iou": 0.7, "min_area": 0},
    {"score_thresh": 0.3, "mask_nms_iou": 0.5, "min_area": 0},
    {"score_thresh": 0.3, "mask_nms_iou": 0.7, "min_area": 0},
    {"score_thresh": 0.35, "mask_nms_iou": 0.5, "min_area": 0},
    {"score_thresh": 0.4, "mask_nms_iou": 0.5, "min_area": 0},
    # min-area alone + with best thr
    {"score_thresh": 0.0, "mask_nms_iou": 0.0, "min_area": 10},
    {"score_thresh": 0.3, "mask_nms_iou": 0.0, "min_area": 10},
    {"score_thresh": 0.3, "mask_nms_iou": 0.0, "min_area": 30},
    # combined
    {"score_thresh": 0.2, "mask_nms_iou": 0.5, "min_area": 10},
    {"score_thresh": 0.25, "mask_nms_iou": 0.5, "min_area": 10},
    {"score_thresh": 0.3, "mask_nms_iou": 0.5, "min_area": 10},
    {"score_thresh": 0.3, "mask_nms_iou": 0.7, "min_area": 10},
]


def _tag(cfg: dict) -> str:
    return (
        f"thr{cfg['score_thresh']:.2f}"
        f"_nms{cfg['mask_nms_iou']:.2f}"
        f"_area{cfg['min_area']}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument(
        "--coco-gt", type=Path, default=Path("data/pannuke/annotations/test.json")
    )
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--max-dets", type=int, default=100)
    args = ap.parse_args()

    true = np.load(args.gt_dir / "masks.npy")
    types = np.load(args.gt_dir / "types.npy")
    maps_root = args.out_root / "instance_maps"
    metrics_root = args.out_root / "metrics"
    maps_root.mkdir(parents=True, exist_ok=True)
    metrics_root.mkdir(parents=True, exist_ok=True)


    rows = []
    baseline_thr03 = None
    best = None

    for cfg in CONFIGS:
        tag = _tag(cfg)
        out_masks = maps_root / f"masks_{tag}.npy"
        t0 = time.time()
        print(f"\n=== {tag} ===")
        stats = coco_to_masks(
            args.preds,
            args.coco_gt,
            out_masks,
            score_thresh=cfg["score_thresh"],
            max_dets_per_image=args.max_dets,
            class_id_mode="zero_based",
            overlap_policy="higher_score_wins",
            mask_nms_iou=cfg["mask_nms_iou"],
            min_area=cfg["min_area"],
        )
        result = evaluate(true, np.load(out_masks), types)
        elapsed = time.time() - t0
        s = result["summary"]
        bt = result["binary_totals"]
        row = {
            **cfg,
            "tag": tag,
            "Average_mPQ": s["Average_mPQ"],
            "Average_bPQ": s["Average_bPQ"],
            "binary_DQ": bt["DQ"],
            "binary_SQ": bt["SQ"],
            "binary_TP": bt["TP"],
            "binary_FP": bt["FP"],
            "binary_FN": bt["FN"],
            "kept_instances": stats["kept_instances"],
            "suppressed_nms": stats["suppressed_nms"],
            "skipped_area": stats["skipped_area"],
            "gap_vs_lkcell_mpq": s["Average_mPQ"] - _LKCELL_L_MPQ,
            "gap_vs_lkcell_bpq": s["Average_bPQ"] - _LKCELL_L_BPQ,
            "elapsed_s": round(elapsed, 1),
            "note": "diagnostic on fold3 test; thr not locked on val",
        }
        rows.append(row)

        if (
            cfg["score_thresh"] == 0.3
            and cfg["mask_nms_iou"] == 0.0
            and cfg["min_area"] == 0
        ):
            baseline_thr03 = row

        if best is None or row["Average_mPQ"] > best["Average_mPQ"]:
            best = row


        print(
            f"mPQ={row['Average_mPQ']:.4f} ({100*row['Average_mPQ']:.2f})  "
            f"bPQ={row['Average_bPQ']:.4f} ({100*row['Average_bPQ']:.2f})  "
            f"FP={row['binary_FP']} FN={row['binary_FN']}  "
            f"nms_sup={row['suppressed_nms']} area_skip={row['skipped_area']}  "
            f"({elapsed:.0f}s)"
        )
        # Drop mask file to save disk (1.7G each) — keep only best at end
        out_masks.unlink(missing_ok=True)

    rows_sorted = sorted(rows, key=lambda r: r["Average_mPQ"], reverse=True)
    (metrics_root / "postprocess_sweep.json").write_text(json.dumps(rows_sorted, indent=2))
    with (metrics_root / "postprocess_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        w.writeheader()
        w.writerows(rows_sorted)

    go_nogo = {
        "best": {k: best[k] for k in best},
        "baseline_thr0.3_no_pp": baseline_thr03,
        "lkcell_l": {"mPQ": _LKCELL_L_MPQ, "bPQ": _LKCELL_L_BPQ},
        "delta_best_vs_thr03": None
        if baseline_thr03 is None
        else best["Average_mPQ"] - baseline_thr03["Average_mPQ"],
        "still_below_lkcell": best["Average_mPQ"] < _LKCELL_L_MPQ,
        "recommend_3fold_train": bool(
            best["Average_mPQ"] >= 0.48 and best["Average_mPQ"] < _LKCELL_L_MPQ
        ),
        "recommend_stop_pq_chase": bool(best["Average_mPQ"] < 0.45),
        "decision_note": (
            "GO 3-fold if best mPQ>=0.48 (still fair to try). "
            "STOP if best<0.45. "
            " Borderline 0.45-0.48 = optional. "
            "Numbers are test-tuned diagnostic upper bound."
        ),
    }
    (metrics_root / "go_nogo_decision.json").write_text(json.dumps(go_nogo, indent=2))


    print("\n" + "=" * 70)
    print("TOP 5 by mPQ (diagnostic; do NOT lock on test for paper):")
    for r in rows_sorted[:5]:
        print(
            f"  {r['tag']:28s}  mPQ={100*r['Average_mPQ']:.2f}  "
            f"bPQ={100*r['Average_bPQ']:.2f}  gap_LK={100*r['gap_vs_lkcell_mpq']:.2f}"
        )
    print("-" * 70)
    print(f"Best: {best['tag']}  mPQ={100*best['Average_mPQ']:.2f}")
    if baseline_thr03:
        d = best["Average_mPQ"] - baseline_thr03["Average_mPQ"]
        print(f"vs thr0.30 only: {100*d:+.2f} mPQ points")
    print(f"vs LKCell-L 50.80: {100*best['gap_vs_lkcell_mpq']:+.2f}")
    print(f"recommend_3fold_train={go_nogo['recommend_3fold_train']}")
    print(f"recommend_stop_pq_chase={go_nogo['recommend_stop_pq_chase']}")
    print(f"Wrote {metrics_root / 'postprocess_sweep.csv'}")


if __name__ == "__main__":
    main()
