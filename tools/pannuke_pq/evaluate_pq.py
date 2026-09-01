"""Independent PanNuke PQ evaluator from saved masks.npy / types.npy.

Implements TissueImageAnalytics/PanNuke-metrics/run.py averaging and prints
TP/FP/FN/DQ/SQ/PQ per class and tissue. Does not require model inference.

Usage:
  python evaluate_pq.py \\
    --true-dir outputs/.../gt_fold3 \\
    --pred-masks outputs/.../instance_maps/masks.npy \\
    --out-dir outputs/.../metrics \\
    --score-tag score0.00
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pq_core import CLASS_NAMES, TISSUE_TYPES, binarize, get_fast_pq, remap_label


def evaluate(true: np.ndarray, pred: np.ndarray, types: np.ndarray) -> dict:
    assert true.shape == pred.shape, (true.shape, pred.shape)
    n = true.shape[0]
    mPQ_all = []
    bPQ_all = []
    per_image_rows = []
    # accumulate class-level TP/FP/FN for reporting
    class_stats = {
        name: {"tp": 0, "fp": 0, "fn": 0, "dq": [], "sq": [], "pq": []}
        for name in CLASS_NAMES
    }
    binary_stats = {"tp": 0, "fp": 0, "fn": 0, "dq": [], "sq": [], "pq": []}

    for i in range(n):
        tissue = str(types[i])
        pq = []
        pred_bin = binarize(pred[i, :, :, :5])
        true_bin = binarize(true[i, :, :, :5])
        if len(np.unique(true_bin)) == 1:
            pq_bin = np.nan
            dq_bin = sq_bin = np.nan
            tp_b = fp_b = fn_b = 0
        else:
            [dq_bin, sq_bin, pq_bin], meta = get_fast_pq(
                remap_label(true_bin), remap_label(pred_bin)
            )
            _, _, _, _, tp_b, fp_b, fn_b = meta
            binary_stats["tp"] += tp_b
            binary_stats["fp"] += fp_b
            binary_stats["fn"] += fn_b
            binary_stats["dq"].append(dq_bin)
            binary_stats["sq"].append(sq_bin)
            binary_stats["pq"].append(pq_bin)

        row = {
            "image_idx": i,
            "tissue": tissue,
            "bPQ": pq_bin,
            "bDQ": dq_bin,
            "bSQ": sq_bin,
            "bTP": tp_b,
            "bFP": fp_b,
            "bFN": fn_b,
        }

        for j, name in enumerate(CLASS_NAMES):
            pred_tmp = remap_label(pred[i, :, :, j].astype("int32"))
            true_tmp = remap_label(true[i, :, :, j].astype("int32"))
            if len(np.unique(true_tmp)) == 1:
                pq_tmp = dq_tmp = sq_tmp = np.nan
                tp = fp = fn = 0
            else:
                [dq_tmp, sq_tmp, pq_tmp], meta = get_fast_pq(true_tmp, pred_tmp)
                _, _, _, _, tp, fp, fn = meta
                class_stats[name]["tp"] += tp
                class_stats[name]["fp"] += fp
                class_stats[name]["fn"] += fn
                class_stats[name]["dq"].append(dq_tmp)
                class_stats[name]["sq"].append(sq_tmp)
                class_stats[name]["pq"].append(pq_tmp)
            pq.append(pq_tmp)
            row[f"{name}_PQ"] = pq_tmp
            row[f"{name}_DQ"] = dq_tmp
            row[f"{name}_SQ"] = sq_tmp
            row[f"{name}_TP"] = tp
            row[f"{name}_FP"] = fp
            row[f"{name}_FN"] = fn

        mPQ_all.append(pq)
        bPQ_all.append([pq_bin])
        row["mPQ_image"] = float(np.nanmean(pq)) if not np.all(np.isnan(pq)) else np.nan
        per_image_rows.append(row)

    # Official averaging (run.py):
    #   mPQ_each_image = nanmean over classes present in GT
    #   per tissue: nanmean of those image scores
    #   Average mPQ = nanmean over tissue means
    #   Average bPQ = nanmean over tissue binary means
    mPQ_each_image = [np.nanmean(pq) for pq in mPQ_all]
    bPQ_each_image = [np.nanmean(pq_bin) for pq_bin in bPQ_all]

    per_class = []
    for j, name in enumerate(CLASS_NAMES):
        vals = [pq[j] for pq in mPQ_all]
        st = class_stats[name]
        per_class.append(
            {
                "class": name,
                "channel": j,
                "PQ": float(np.nanmean(vals)),
                "DQ": float(np.nanmean(st["dq"])) if st["dq"] else float("nan"),
                "SQ": float(np.nanmean(st["sq"])) if st["sq"] else float("nan"),
                "TP": int(st["tp"]),
                "FP": int(st["fp"]),
                "FN": int(st["fn"]),
            }
        )

    per_tissue = []
    all_tissue_mPQ = []
    all_tissue_bPQ = []
    for tissue_name in TISSUE_TYPES:
        indices = [i for i, x in enumerate(types) if str(x) == tissue_name]
        tissue_PQ = [mPQ_each_image[i] for i in indices]
        tissue_PQ_bin = [bPQ_each_image[i] for i in indices]
        m_t = float(np.nanmean(tissue_PQ)) if tissue_PQ else float("nan")
        b_t = float(np.nanmean(tissue_PQ_bin)) if tissue_PQ_bin else float("nan")
        all_tissue_mPQ.append(m_t)
        all_tissue_bPQ.append(b_t)

        # aggregate TP/FP/FN for binary over this tissue
        tp = sum(per_image_rows[i]["bTP"] for i in indices)
        fp = sum(per_image_rows[i]["bFP"] for i in indices)
        fn = sum(per_image_rows[i]["bFN"] for i in indices)
        per_tissue.append(
            {
                "tissue": tissue_name,
                "n_images": len(indices),
                "mPQ": m_t,
                "bPQ": b_t,
                "bTP": tp,
                "bFP": fp,
                "bFN": fn,
                "bDQ": float(
                    np.nanmean([per_image_rows[i]["bDQ"] for i in indices])
                )
                if indices
                else float("nan"),
                "bSQ": float(
                    np.nanmean([per_image_rows[i]["bSQ"] for i in indices])
                )
                if indices
                else float("nan"),
            }
        )

    summary = {
        "Average_mPQ": float(np.nanmean(all_tissue_mPQ)),
        "Average_bPQ": float(np.nanmean(all_tissue_bPQ)),
        "Neoplastic_PQ": per_class[0]["PQ"],
        "Inflammatory_PQ": per_class[1]["PQ"],
        "Connective_PQ": per_class[2]["PQ"],
        "Dead_PQ": per_class[3]["PQ"],
        "Epithelial_PQ": per_class[4]["PQ"],
        "n_images": n,
        "protocol": {
            "match_iou": 0.5,
            "mPQ": "nanmean over tissue means of per-image class-nanmean PQ",
            "bPQ": "nanmean over tissue means of binary PQ",
            "source": "TissueImageAnalytics/PanNuke-metrics/run.py",
        },
    }
    return {
        "summary": summary,
        "per_class": per_class,
        "per_tissue": per_tissue,
        "per_image": per_image_rows,
        "binary_totals": {
            "TP": binary_stats["tp"],
            "FP": binary_stats["fp"],
            "FN": binary_stats["fn"],
            "DQ": float(np.nanmean(binary_stats["dq"])) if binary_stats["dq"] else float("nan"),
            "SQ": float(np.nanmean(binary_stats["sq"])) if binary_stats["sq"] else float("nan"),
            "PQ": float(np.nanmean(binary_stats["pq"])) if binary_stats["pq"] else float("nan"),
        },
    }


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--true-dir", type=Path, required=True)
    ap.add_argument("--pred-masks", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    true = np.load(args.true_dir / "masks.npy")
    types = np.load(args.true_dir / "types.npy")
    pred = np.load(args.pred_masks)
    result = evaluate(true, pred, types)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    (out / f"summary{suffix}.json").write_text(json.dumps(result["summary"], indent=2))
    (out / f"full_result{suffix}.json").write_text(
        json.dumps(
            {
                "summary": result["summary"],
                "per_class": result["per_class"],
                "per_tissue": result["per_tissue"],
                "binary_totals": result["binary_totals"],
            },
            indent=2,
        )
    )
    _write_csv(out / f"per_class_metrics{suffix}.csv", result["per_class"])
    _write_csv(out / f"per_tissue_metrics{suffix}.csv", result["per_tissue"])
    _write_csv(out / f"per_image_metrics{suffix}.csv", result["per_image"])

    s = result["summary"]
    print("=" * 60)
    print(f"Average mPQ: {s['Average_mPQ']:.6f}  ({100*s['Average_mPQ']:.2f})")
    print(f"Average bPQ: {s['Average_bPQ']:.6f}  ({100*s['Average_bPQ']:.2f})")
    print("-" * 60)
    for row in result["per_class"]:
        print(
            f"{row['class']:14s}  PQ={row['PQ']:.4f}  DQ={row['DQ']:.4f}  "
            f"SQ={row['SQ']:.4f}  TP={row['TP']} FP={row['FP']} FN={row['FN']}"
        )
    print("-" * 60)
    bt = result["binary_totals"]
    print(
        f"Binary total   PQ={bt['PQ']:.4f}  DQ={bt['DQ']:.4f}  SQ={bt['SQ']:.4f}  "
        f"TP={bt['TP']} FP={bt['FP']} FN={bt['FN']}"
    )
    for row in result["per_tissue"]:
        print(
            f"{row['tissue']:14s}  mPQ={row['mPQ']:.4f}  bPQ={row['bPQ']:.4f}  "
            f"bTP={row['bTP']} bFP={row['bFP']} bFN={row['bFN']}"
        )
    print(f"Wrote metrics to {out}")


if __name__ == "__main__":
    main()
