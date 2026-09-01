#!/usr/bin/env python3
"""Threshold sweep + visualizations on saved predictions (no re-inference).

  python run_threshold_sweep.py \\
    --preds outputs/.../coco_instances_results.json \\
    --gt-dir outputs/.../gt_fold3 \\
    --out-root outputs/pannuke_fold3_audit_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from convert_preds import coco_to_masks
from evaluate_pq import evaluate


THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]


def visualize(gt_masks, pred_masks, image_dir: Path, out_dir: Path, n: int = 20):
    import matplotlib.pyplot as plt
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    idxs = rng.choice(gt_masks.shape[0], size=min(n, gt_masks.shape[0]), replace=False)
    colors = np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
        ],
        dtype=np.uint8,
    )

    def overlay(img, masks_chw):
        vis = img.copy()
        for ch in range(5):
            m = masks_chw[:, :, ch] > 0
            if not m.any():
                continue
            for c in range(3):
                channel = vis[:, :, c]
                channel[m] = (0.45 * channel[m] + 0.55 * colors[ch, c]).astype(np.uint8)
        return vis

    for i, idx in enumerate(idxs):
        path = image_dir / f"{idx:06d}.png"
        if not path.exists():
            continue
        img = np.array(Image.open(path).convert("RGB"))
        gt_vis = overlay(img, gt_masks[idx])
        pr_vis = overlay(img, pred_masks[idx])
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(img)
        ax[0].set_title(f"Image {idx}")
        ax[1].imshow(gt_vis)
        ax[1].set_title("GT")
        ax[2].imshow(pr_vis)
        ax[2].set_title("Pred")
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"overlay_{idx:06d}.png", dpi=120)
        plt.close(fig)
    print(f"Wrote {len(list(out_dir.glob('overlay_*.png')))} overlays to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument("--coco-gt", type=Path, default=Path("data/pannuke/annotations/test.json"))
    ap.add_argument("--image-dir", type=Path, default=Path("data/pannuke/images/test"))
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    ap.add_argument("--viz-n", type=int, default=20)
    ap.add_argument(
        "--also-legacy-bug",
        action="store_true",
        help="Also evaluate one_based_legacy + id misalignment converted maps for ablation.",
    )
    args = ap.parse_args()

    true = np.load(args.gt_dir / "masks.npy")
    types = np.load(args.gt_dir / "types.npy")
    maps_root = args.out_root / "instance_maps"
    metrics_root = args.out_root / "metrics"
    maps_root.mkdir(parents=True, exist_ok=True)
    metrics_root.mkdir(parents=True, exist_ok=True)

    sweep = []
    for thr in args.thresholds:
        tag = f"score{thr:.2f}"
        out_masks = maps_root / f"masks_{tag}.npy"
        print(f"\n=== threshold {thr} ===")
        stats = coco_to_masks(
            args.preds,
            args.coco_gt,
            out_masks,
            score_thresh=thr,
            max_dets_per_image=100,
            class_id_mode="zero_based",
            overlap_policy="higher_score_wins",
        )
        result = evaluate(true, np.load(out_masks), types)
        row = {
            "score_thresh": thr,
            "Average_mPQ": result["summary"]["Average_mPQ"],
            "Average_bPQ": result["summary"]["Average_bPQ"],
            **{f"{c['class']}_PQ": c["PQ"] for c in result["per_class"]},
            "kept_instances": stats["kept_instances"],
            "note": "analysis-only threshold sweep; do not select on test without label",
        }
        sweep.append(row)
        (metrics_root / f"summary_{tag}.json").write_text(
            json.dumps({"conversion": stats, "summary": result["summary"],
                        "per_class": result["per_class"],
                        "per_tissue": result["per_tissue"],
                        "binary_totals": result["binary_totals"]}, indent=2)
        )
        print(
            f"mPQ={row['Average_mPQ']:.4f} ({100*row['Average_mPQ']:.2f})  "
            f"bPQ={row['Average_bPQ']:.4f} ({100*row['Average_bPQ']:.2f})"
        )

    (metrics_root / "threshold_sweep.json").write_text(json.dumps(sweep, indent=2))

    # Primary reported maps at score 0.0 (full retained set after top-100)
    primary = maps_root / "masks_score0.00.npy"
    if primary.exists():
        visualize(
            true,
            np.load(primary),
            args.image_dir,
            args.out_root / "visualizations",
            n=args.viz_n,
        )

    print("\nSweep summary (analysis only):")
    for r in sweep:
        print(
            f"  thr={r['score_thresh']:.2f}: mPQ={100*r['Average_mPQ']:.2f}  "
            f"bPQ={100*r['Average_bPQ']:.2f}"
        )


if __name__ == "__main__":
    main()
