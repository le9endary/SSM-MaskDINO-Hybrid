#!/usr/bin/env python3
"""
Validate CoNSeP COCO conversion + Detectron2 registration.

Writes visual overlays under $DATA_ROOT/consep/meta/validation_viz/ for manual
inspection. This command performs data validation only.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
from repo_paths import data_root, require_exists

CONSEP = data_root() / "consep"
VIZ = CONSEP / "meta" / "validation_viz"

# BGR-ish vivid colors for classes 0..3
CLASS_COLORS = {
    0: (255, 200, 50),    # miscellaneous — yellow
    1: (50, 180, 255),    # inflammatory — cyan
    2: (255, 80, 80),     # epithelial — red
    3: (80, 220, 120),    # spindle — green
}
CLASS_NAMES = ["miscellaneous", "inflammatory", "epithelial", "spindle"]


def load_coco(split: str):
    with open(CONSEP / "annotations" / f"{split}.json") as f:
        return json.load(f)


def draw_overlay(img: Image.Image, anns, categories_by_id) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for ann in anns:
        cid = int(ann["category_id"])
        color = CLASS_COLORS[cid] + (90,)
        outline = CLASS_COLORS[cid] + (220,)
        for poly in ann["segmentation"]:
            if len(poly) < 6:
                continue
            xy = list(zip(poly[0::2], poly[1::2]))
            draw.polygon(xy, fill=color, outline=outline)
        x, y, w, h = ann["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=outline, width=1)
    return Image.alpha_composite(base, overlay).convert("RGB")


def validate_json_splits():
    require_exists(CONSEP, "converted CoNSeP dataset")
    report = {}
    for split, expected_n in [("train", 27), ("test", 14)]:
        coco = load_coco(split)
        imgs = coco["images"]
        anns = coco["annotations"]
        cats = coco["categories"]
        assert len(imgs) == expected_n, f"{split}: expected {expected_n} images, got {len(imgs)}"
        assert [c["id"] for c in cats] == [0, 1, 2, 3], "category ids must be 0..3 contiguous"
        assert [c["name"] for c in cats] == CLASS_NAMES

        # file paths resolve
        img_dir = CONSEP / "images" / split
        missing = []
        bad_size = []
        for im in imgs:
            p = img_dir / im["file_name"]
            if not p.exists():
                missing.append(str(p))
                continue
            with Image.open(p) as im_pil:
                if im_pil.size != (1000, 1000):
                    bad_size.append(im["file_name"])
                if list(im_pil.size) != [im["width"], im["height"]]:
                    bad_size.append(im["file_name"] + "(json size mismatch)")
        assert not missing, f"missing images: {missing[:5]}"
        assert not bad_size, f"bad sizes: {bad_size[:5]}"

        # category_id range + counts
        cc = Counter(a["category_id"] for a in anns)
        assert set(cc) <= {0, 1, 2, 3}
        # every image has at least one ann
        by_img = Counter(a["image_id"] for a in anns)
        empty = [im["id"] for im in imgs if by_img[im["id"]] == 0]
        assert not empty, f"{split} images with 0 anns: {empty}"

        # bbox inside image
        id_to_wh = {im["id"]: (im["width"], im["height"]) for im in imgs}
        for a in anns:
            w, h = id_to_wh[a["image_id"]]
            x, y, bw, bh = a["bbox"]
            assert bw > 0 and bh > 0
            assert x >= 0 and y >= 0
            assert x + bw <= w + 1e-3 and y + bh <= h + 1e-3
            assert a["area"] > 0
            assert a["iscrowd"] == 0
            assert len(a["segmentation"]) >= 1

        report[split] = {
            "num_images": len(imgs),
            "num_annotations": len(anns),
            "class_counts": {CLASS_NAMES[k]: cc[k] for k in sorted(cc)},
            "mean_anns_per_image": round(len(anns) / len(imgs), 1),
        }
    return report


def write_visuals(n_per_split: int = 3):
    VIZ.mkdir(parents=True, exist_ok=True)
    written = []
    for split in ("train", "test"):
        coco = load_coco(split)
        anns_by = {}
        for a in coco["annotations"]:
            anns_by.setdefault(a["image_id"], []).append(a)
        # pick high-density + mid + first
        ranked = sorted(
            coco["images"],
            key=lambda im: len(anns_by.get(im["id"], [])),
            reverse=True,
        )
        picks = []
        if ranked:
            picks.append(ranked[0])
            picks.append(ranked[len(ranked) // 2])
            picks.append(ranked[-1])
        picks = picks[:n_per_split]
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        for im in picks:
            img_path = CONSEP / "images" / split / im["file_name"]
            img = Image.open(img_path).convert("RGB")
            anns = anns_by[im["id"]]
            out = draw_overlay(img, anns, cats)
            # side-by-side with official overlay if present
            raw_ov = (
                data_root()
                / "consep_raw"
                / "official"
                / "CoNSeP"
                / ("Train" if split == "train" else "Test")
                / "Overlay"
                / im["file_name"]
            )
            panels = [img, out]
            labels = ["RGB", f"COCO GT ({len(anns)} inst)"]
            if raw_ov.exists():
                panels.append(Image.open(raw_ov).convert("RGB"))
                labels.append("Official Overlay")
            canvas = Image.new("RGB", (1000 * len(panels), 1000 + 40), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for i, (p, lab) in enumerate(zip(panels, labels)):
                canvas.paste(p, (i * 1000, 40))
                draw.text((i * 1000 + 10, 10), lab, fill=(255, 255, 255))
            out_path = VIZ / f"{split}_{im['file_name'].replace('.png', '_viz.png')}"
            canvas.save(out_path)
            written.append(str(out_path))
    return written


def validate_detectron2():
    sys.path.insert(0, str(REPO_ROOT / "MaskDINO"))
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances
    from detectron2.structures import BoxMode
    import detectron2.data.detection_utils as utils

    # Clear if re-running
    for name in ("consep_train", "consep_test"):
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
            MetadataCatalog.remove(name)

    register_coco_instances(
        "consep_train",
        {},
        str(CONSEP / "annotations" / "train.json"),
        str(CONSEP / "images" / "train"),
    )
    register_coco_instances(
        "consep_test",
        {},
        str(CONSEP / "annotations" / "test.json"),
        str(CONSEP / "images" / "test"),
    )

    # Explicit metadata (Detectron2 thing_classes)
    for name in ("consep_train", "consep_test"):
        MetadataCatalog.get(name).thing_classes = CLASS_NAMES

    results = {}
    for name, split in [("consep_train", "train"), ("consep_test", "test")]:
        ds = DatasetCatalog.get(name)
        meta = MetadataCatalog.get(name)
        assert meta.thing_classes == CLASS_NAMES
        assert len(ds) == (27 if split == "train" else 14)

        # Load first image via Detectron2 utils (catches wrong image_root)
        sample = max(ds, key=lambda d: len(d["annotations"]))
        img = utils.read_image(sample["file_name"], format="RGB")
        assert img.shape == (1000, 1000, 3), img.shape

        # category ids in loaded dicts
        cats = {a["category_id"] for d in ds for a in d["annotations"]}
        assert cats <= {0, 1, 2, 3}

        # bbox mode
        modes = {a.get("bbox_mode") for d in ds for a in d["annotations"]}
        assert modes == {BoxMode.XYWH_ABS}

        # segmentation present
        assert all(len(a["segmentation"]) > 0 for a in sample["annotations"])

        results[name] = {
            "n_images": len(ds),
            "thing_classes": list(meta.thing_classes),
            "sample_file": sample["file_name"],
            "sample_n_anns": len(sample["annotations"]),
            "loaded_image_shape": list(img.shape),
            "category_ids_seen": sorted(cats),
            "image_root": meta.image_root,
            "json_file": meta.json_file,
        }
    return results


def main():
    print("=== JSON / filesystem checks ===")
    report = validate_json_splits()
    print(json.dumps(report, indent=2))

    print("\n=== Writing visual overlays ===")
    viz = write_visuals()
    for p in viz:
        print(" ", p)

    print("\n=== Detectron2 registration / loading ===")
    d2 = validate_detectron2()
    print(json.dumps(d2, indent=2))

    out = {
        "json_report": report,
        "viz_files": viz,
        "detectron2": d2,
        "status": "ALL_CHECKS_PASSED",
    }
    out_path = CONSEP / "meta" / "validation_report.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
