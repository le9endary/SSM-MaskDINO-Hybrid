"""Export fold-3 ground truth in official PanNuke-metrics format.

Sources:
  - Masks / categories: COCO test.json produced by data/convert_pannuke_hf.py
    (categories 0..4 = neoplastic..epithelial; image_id contiguous 0..N-1)
  - Tissue types: HuggingFace RationAI/PanNuke fold3 (same order as convert script)

Does NOT overwrite; writes under a versioned output dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

from pq_core import CLASS_NAMES, TISSUE_NORMALIZE


def _decode_seg(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rles = mask_util.frPyObjects(seg, h, w)
        rle = mask_util.merge(rles)
    else:
        rle = seg
        if isinstance(rle.get("counts"), list):
            rle = mask_util.frPyObjects(rle, h, w)
    return mask_util.decode(rle).astype(bool)


def export_from_coco_and_hf(
    coco_json: Path,
    out_dir: Path,
    hf_name: str = "RationAI/PanNuke",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with coco_json.open() as f:
        coco = json.load(f)

    images = sorted(coco["images"], key=lambda x: int(x["id"]))
    n = len(images)
    h, w, c = 256, 256, 5
    assert [im["id"] for im in images] == list(range(n)), (
        "COCO image_ids must be contiguous 0..N-1 for index alignment "
        "(fixes previous id-1 bug in run_all_mpq_evals.py)."
    )

    anns_by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    masks = np.zeros((n, h, w, c), dtype=np.uint16)
    counters = np.ones((n, c), dtype=np.uint32)

    for im in images:
        idx = int(im["id"])
        for a in anns_by_img.get(idx, []):
            cat = int(a["category_id"])
            if cat < 0 or cat >= c:
                raise ValueError(f"Unexpected category_id={cat} on image {idx}")
            m = _decode_seg(a, h, w)
            if not m.any():
                continue
            inst = int(counters[idx, cat])
            # Later annotations overwrite earlier on overlap (same as GT export convention).
            masks[idx, :, :, cat][m] = inst
            counters[idx, cat] += 1

    # Tissue types from HF in the same fold3 order used by convert_pannuke_hf.py
    from datasets import load_dataset

    ds = load_dataset(hf_name)
    fold3 = ds["fold3"]
    assert len(fold3) == n, f"HF fold3 len {len(fold3)} != COCO n {n}"
    tissue_names = fold3.features["tissue"].names
    types = []
    for i in range(n):
        tissue = tissue_names[int(fold3[i]["tissue"])]
        tissue = TISSUE_NORMALIZE.get(tissue, tissue).replace(" ", "_")
        types.append(tissue)

    np.save(out_dir / "masks.npy", masks)
    np.save(out_dir / "types.npy", np.array(types, dtype="<U32"))
    meta = {
        "n_images": n,
        "shape": list(masks.shape),
        "class_channels": {i: n for i, n in enumerate(CLASS_NAMES)},
        "source_coco": str(coco_json),
        "source_hf": hf_name,
        "split": "fold3",
        "background": "0 inside each class channel (PanNuke-metrics)",
        "citation": "TissueImageAnalytics/PanNuke-metrics README channel order",
    }
    (out_dir / "gt_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote GT to {out_dir}")
    for ch, name in enumerate(CLASS_NAMES):
        nonempty = int(np.any(masks[:, :, :, ch] > 0, axis=(1, 2)).sum())
        print(f"  {name}: images_with_gt={nonempty}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--coco-json",
        type=Path,
        default=Path("data/pannuke/annotations/test.json"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/pannuke_fold3_audit_v1/gt_fold3"),
    )
    args = ap.parse_args()
    export_from_coco_and_hf(args.coco_json, args.out_dir)


if __name__ == "__main__":
    main()
