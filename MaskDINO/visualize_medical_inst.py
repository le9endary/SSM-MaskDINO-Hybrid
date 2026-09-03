#!/usr/bin/env python3
"""
Generate qualitative instance-segmentation panels for BUSI and Cellnuclei.

PanNuke-style layout (matches Figure 3 in the paper):
  Input | Expert annotation | Predicted instances

Modes:
  gt_only       - Input + GT only (no model required)
  compare       - Input + GT + SSM-MaskDINO (+ optional Baseline column)

Usage:
  python visualize_medical_inst.py --dataset busi --mode gt_only --num-images 12
  python visualize_medical_inst.py --dataset cellnuclei --mode compare \\
      --config configs/medical/ssm_maskdino_cellnuclei.yaml \\
      --weights /path/to/model_final.pth \\
      --baseline-config configs/medical/maskdino_R50_cellnuclei_30ep.yaml \\
      --baseline-weights /path/to/baseline_model_final.pth
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent.parent / "data"))
OUT_ROOT = Path(__file__).resolve().parent / "output" / "qualitative_candidates"

# BUSI / Cellnuclei: single foreground class, one overlay color for all panels.
BINARY_COLOR = (0, 200, 80)
PRED_COLOR = BINARY_COLOR
BASELINE_COLOR = BINARY_COLOR


def load_coco(split: str, dataset: str) -> dict:
    ann_path = DATA_ROOT / dataset / "annotations" / f"{split}.json"
    with open(ann_path) as f:
        return json.load(f)


def group_annotations(coco: dict) -> dict[int, list]:
    grouped: dict[int, list] = {}
    for ann in coco["annotations"]:
        grouped.setdefault(ann["image_id"], []).append(ann)
    return grouped


def draw_instances(
    img: Image.Image,
    annotations: list,
    color: tuple[int, int, int],
    score_thresh: float = 0.0,
    detections: list | None = None,
) -> Image.Image:
    """Overlay instance masks and boxes."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    items = detections if detections is not None else annotations
    for item in items:
        if detections is not None:
            if item.get("score", 1.0) < score_thresh:
                continue
            bbox = item["bbox"]
            seg = item.get("segmentation")
        else:
            bbox = item["bbox"]
            seg = item.get("segmentation")

        x, y, w, h = bbox
        draw.rectangle([x, y, x + w, y + h], outline=color + (255,), width=2)

        if seg:
            polys = seg if isinstance(seg[0], list) else [seg]
            for poly in polys:
                if len(poly) >= 6:
                    pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
                    draw.polygon(pts, fill=color + (70,), outline=color + (220,))

    return Image.alpha_composite(base, overlay).convert("RGB")


def make_panel(
    img: Image.Image,
    panels: list[tuple[str, Image.Image]],
    header_h: int = 28,
    gap: int = 8,
) -> Image.Image:
    w, h = img.size
    n = len(panels)
    canvas = Image.new("RGB", (n * w + (n - 1) * gap, h + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    for i, (title, panel_img) in enumerate(panels):
        x0 = i * (w + gap)
        draw.text((x0 + 8, 6), title, fill=(0, 0, 0), font=font)
        canvas.paste(panel_img, (x0, header_h))
    return canvas


def select_images(coco: dict, grouped: dict, num_images: int, seed: int, dataset: str) -> list:
    """Pick visually interesting test images."""
    images = coco["images"]
    if dataset == "cellnuclei":
        ranked = sorted(images, key=lambda im: len(grouped.get(im["id"], [])), reverse=True)
        pool = ranked[: max(num_images * 4, 20)]
    else:
        pool = images[:]
    random.seed(seed)
    random.shuffle(pool)
    return pool[:num_images]


def run_gt_only(dataset: str, split: str, num_images: int, seed: int) -> Path:
    out_dir = OUT_ROOT / dataset / "gt_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)

    coco = load_coco(split, dataset)
    grouped = group_annotations(coco)
    img_dir = DATA_ROOT / dataset / "images" / split
    selected = select_images(coco, grouped, num_images, seed, dataset)

    manifest = []
    for i, im_info in enumerate(selected):
        img_path = img_dir / im_info["file_name"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        anns = grouped.get(im_info["id"], [])
        gt = draw_instances(img, anns, BINARY_COLOR)
        panel = make_panel(
            img,
            [
                ("Input", img),
                (f"Expert annotation ({len(anns)})", gt),
            ],
        )
        fname = f"{dataset}_{split}_{im_info['file_name'].replace('.png', '')}_gt.png"
        out_path = out_dir / fname
        panel.save(out_path)
        manifest.append(
            {
                "file": str(out_path.relative_to(OUT_ROOT.parent)),
                "image_id": im_info["id"],
                "file_name": im_info["file_name"],
                "num_instances": len(anns),
            }
        )
        print(f"  saved {out_path}")

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n{len(manifest)} candidates -> {out_dir}")
    return out_dir


def run_compare(
    dataset: str,
    split: str,
    num_images: int,
    seed: int,
    config: str,
    weights: str,
    baseline_config: str | None,
    baseline_weights: str | None,
    score_thresh: float,
) -> Path:
    import sys
    import torch
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    sys.path.insert(0, str(Path(__file__).parent))
    from maskdino import add_maskdino_config

    out_dir = OUT_ROOT / dataset / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    def build_predictor(cfg_path: str, w_path: str):
        cfg = get_cfg()
        add_maskdino_config(cfg)
        cfg.merge_from_file(cfg_path)
        cfg.MODEL.WEIGHTS = w_path
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        cfg.INPUT.MIN_SIZE_TEST = 256
        cfg.INPUT.MAX_SIZE_TEST = 256
        return DefaultPredictor(cfg)

    model_pred = build_predictor(config, weights)
    base_pred = (
        build_predictor(baseline_config, baseline_weights)
        if baseline_config and baseline_weights
        else None
    )

    coco = load_coco(split, dataset)
    grouped = group_annotations(coco)
    img_dir = DATA_ROOT / dataset / "images" / split
    selected = select_images(coco, grouped, num_images, seed, dataset)

    def instances_to_dets(instances, thresh: float) -> list:
        dets = []
        boxes = instances.pred_boxes.tensor.numpy() if instances.has("pred_boxes") else []
        scores = instances.scores.numpy() if instances.has("scores") else []
        masks = instances.pred_masks.numpy() if instances.has("pred_masks") else []
        for j in range(len(scores)):
            if scores[j] < thresh:
                continue
            x1, y1, x2, y2 = boxes[j]
            det = {
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(scores[j]),
            }
            if len(masks) > j:
                mask = masks[j].astype(np.uint8)
                ys, xs = np.where(mask)
                if len(xs) > 0:
                    det["segmentation"] = [
                        [float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1])]
                    ]
            dets.append(det)
        return dets

    manifest = []
    for im_info in selected:
        img_path = img_dir / im_info["file_name"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        anns = grouped.get(im_info["id"], [])
        gt = draw_instances(img, anns, BINARY_COLOR)

        img_np = np.array(img)
        model_out = model_pred(img_np)["instances"].to("cpu")
        model_dets = instances_to_dets(model_out, score_thresh)
        model_vis = draw_instances(img, [], PRED_COLOR, detections=model_dets)

        panels = [("Input", img), (f"Expert annotation ({len(anns)})", gt)]
        if base_pred is not None:
            base_out = base_pred(img_np)["instances"].to("cpu")
            base_dets = instances_to_dets(base_out, score_thresh)
            base_vis = draw_instances(img, [], BASELINE_COLOR, detections=base_dets)
            panels.append((f"MambaVision baseline ({len(base_dets)})", base_vis))
        panels.append((f"SSM-MaskDINO ({len(model_dets)})", model_vis))

        panel = make_panel(img, panels)
        stem = im_info["file_name"].replace(".png", "")
        out_path = out_dir / f"{dataset}_{split}_{stem}_compare.png"
        panel.save(out_path)
        manifest.append(
            {
                "file": str(out_path.relative_to(OUT_ROOT.parent)),
                "image_id": im_info["id"],
                "file_name": im_info["file_name"],
                "gt_instances": len(anns),
                "predicted_detections": len(model_dets),
            }
        )
        print(f"  saved {out_path}")

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["busi", "cellnuclei"], required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", choices=["gt_only", "compare"], default="gt_only")
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--weights", type=str, default="")
    parser.add_argument("--baseline-config", type=str, default="")
    parser.add_argument("--baseline-weights", type=str, default="")
    parser.add_argument("--score-thresh", type=float, default=0.3)
    args = parser.parse_args()

    if args.mode == "gt_only":
        run_gt_only(args.dataset, args.split, args.num_images, args.seed)
    else:
        if not args.config or not args.weights:
            raise SystemExit("compare mode requires --config and --weights")
        run_compare(
            args.dataset,
            args.split,
            args.num_images,
            args.seed,
            args.config,
            args.weights,
            args.baseline_config or None,
            args.baseline_weights or None,
            args.score_thresh,
        )


if __name__ == "__main__":
    main()
