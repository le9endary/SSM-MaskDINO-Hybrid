#!/usr/bin/env python3
"""
Visualize MaskDINO predictions vs ground truth on PanNuke test set.

Usage (on GPU machine with detectron2 + mambavision installed):
    cd MaskDINO
    python visualize_results.py --mode predict_and_visualize

Usage (on any machine, if predictions already saved):
    python visualize_results.py --mode visualize_only

This script:
1. Runs inference with SSM-MaskDINO (MambaVision-T + F2-F5 routing + BiMambaMixer)
2. Saves predictions
3. Draws GT + predictions side by side on selected test images
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random

# Colors for 5 PanNuke classes
CLASS_COLORS = {
    0: (255, 0, 0),      # Neoplastic - Red
    1: (0, 255, 0),      # Inflammatory - Green
    2: (0, 0, 255),      # Connective - Blue
    3: (255, 255, 0),    # Dead - Yellow
    4: (255, 0, 255),    # Epithelial - Magenta
}

CLASS_NAMES = {
    0: "Neoplastic",
    1: "Inflammatory",
    2: "Connective",
    3: "Dead",
    4: "Epithelial",
}

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent.parent / "data")) / "pannuke"
OUTPUT_VIS_DIR = Path(__file__).parent / "output" / "visualizations"


def load_test_annotations():
    """Load COCO test annotations."""
    ann_path = DATA_ROOT / "annotations" / "test.json"
    with open(ann_path) as f:
        coco = json.load(f)
    return coco


def draw_instances_on_image(img, annotations, alpha=0.4):
    """Draw instance masks and bboxes on an image."""
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)

    for ann in annotations:
        cat_id = ann["category_id"]
        color = CLASS_COLORS[cat_id]
        bbox = ann["bbox"]  # [x, y, w, h]

        # Draw bbox
        x, y, w, h = bbox
        draw.rectangle([x, y, x+w, y+h], outline=color, width=2)

        # Draw segmentation polygons filled
        if "segmentation" in ann and ann["segmentation"]:
            for poly in ann["segmentation"]:
                if len(poly) >= 6:
                    points = [(poly[i], poly[i+1]) for i in range(0, len(poly), 2)]
                    draw.polygon(points, fill=color + (int(255*alpha),), outline=color)

    # Blend
    result = Image.blend(img.convert("RGBA"), overlay.convert("RGBA"), alpha=0.6)
    return result.convert("RGB")


def draw_detections_on_image(img, detections, score_thresh=0.3):
    """Draw model predictions (boxes + masks + scores) on image."""
    overlay = img.copy().convert("RGBA")
    draw = ImageDraw.Draw(overlay)

    for det in detections:
        if det["score"] < score_thresh:
            continue
        cat_id = det["category_id"]
        color = CLASS_COLORS[cat_id]
        bbox = det["bbox"]
        score = det["score"]

        x, y, w, h = bbox
        draw.rectangle([x, y, x+w, y+h], outline=color, width=2)

        label = f"{CLASS_NAMES[cat_id][:3]} {score:.2f}"
        draw.text((x, max(0, y-12)), label, fill=color)

        if "segmentation" in det:
            seg = det["segmentation"]
            if isinstance(seg, list):
                for poly in seg:
                    if len(poly) >= 6:
                        points = [(poly[i], poly[i+1]) for i in range(0, len(poly), 2)]
                        draw.polygon(points, fill=color + (80,), outline=color)

    return overlay.convert("RGB")


def create_legend():
    """Create a color legend image."""
    legend = Image.new("RGB", (200, 140), (255, 255, 255))
    draw = ImageDraw.Draw(legend)
    y = 10
    draw.text((10, y), "Legend:", fill=(0, 0, 0))
    y += 20
    for cat_id, name in CLASS_NAMES.items():
        color = CLASS_COLORS[cat_id]
        draw.rectangle([10, y, 30, y+15], fill=color)
        draw.text((35, y), name, fill=(0, 0, 0))
        y += 20
    return legend


def visualize_gt_only(num_images=8, seed=42):
    """Visualize ground truth annotations on test images."""
    print("Loading test annotations...")
    coco = load_test_annotations()

    img_dir = DATA_ROOT / "images" / "test"
    os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)

    # Group annotations by image_id
    img_anns = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        if img_id not in img_anns:
            img_anns[img_id] = []
        img_anns[img_id].append(ann)

    # Select images with many annotations (more interesting)
    imgs_sorted = sorted(coco["images"], key=lambda x: len(img_anns.get(x["id"], [])), reverse=True)

    random.seed(seed)
    selected = imgs_sorted[:num_images*3]
    random.shuffle(selected)
    selected = selected[:num_images]

    print(f"Generating GT visualizations for {len(selected)} images...")

    for i, img_info in enumerate(selected):
        img_id = img_info["id"]
        img_path = img_dir / img_info["file_name"]

        if not img_path.exists():
            print(f"  Skipping {img_path} (not found)")
            continue

        img = Image.open(img_path).convert("RGB")
        anns = img_anns.get(img_id, [])

        # Create side-by-side: original | GT overlay
        gt_overlay = draw_instances_on_image(img, anns)

        combined = Image.new("RGB", (256*2 + 10, 256 + 30), (255, 255, 255))
        combined.paste(img, (0, 30))
        combined.paste(gt_overlay, (266, 30))

        draw = ImageDraw.Draw(combined)
        draw.text((100, 5), "Original", fill=(0, 0, 0))
        draw.text((350, 5), f"GT ({len(anns)} nuclei)", fill=(0, 0, 0))

        out_path = OUTPUT_VIS_DIR / f"gt_sample_{i:02d}.png"
        combined.save(out_path)
        print(f"  Saved: {out_path}")

    # Save legend
    legend = create_legend()
    legend.save(OUTPUT_VIS_DIR / "legend.png")
    print(f"\nDone! Visualizations saved to: {OUTPUT_VIS_DIR}")


def run_inference_and_visualize(config_path, weights_path, num_images=8):
    """Run MaskDINO inference and create comparison visualizations.
    
    REQUIRES: detectron2, mambavision, CUDA GPU
    Run this on the training machine.
    """
    try:
        import torch
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from detectron2.utils.visualizer import Visualizer, ColorMode
        from detectron2.data import MetadataCatalog
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from register_pannuke import register_pannuke
        from maskdino import add_maskdino_config
    except ImportError as e:
        print(f"ERROR: Missing dependency: {e}")
        print("This mode requires detectron2 + mambavision + CUDA.")
        print("Run on your GPU training machine.")
        return

    register_pannuke()

    cfg = get_cfg()
    add_maskdino_config(cfg)
    cfg.merge_from_file(config_path)
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.INPUT.MIN_SIZE_TEST = 256
    cfg.INPUT.MAX_SIZE_TEST = 256

    predictor = DefaultPredictor(cfg)

    # Load test images
    coco = load_test_annotations()
    img_dir = DATA_ROOT / "images" / "test"

    img_anns = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        if img_id not in img_anns:
            img_anns[img_id] = []
        img_anns[img_id].append(ann)

    # Pick images with many nuclei
    imgs_sorted = sorted(coco["images"], key=lambda x: len(img_anns.get(x["id"], [])), reverse=True)
    selected = imgs_sorted[:num_images]

    os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)
    print(f"Running inference on {len(selected)} images...")

    for i, img_info in enumerate(selected):
        img_id = img_info["id"]
        img_path = img_dir / img_info["file_name"]
        anns = img_anns.get(img_id, [])

        img_np = np.array(Image.open(img_path).convert("RGB"))
        outputs = predictor(img_np)

        instances = outputs["instances"].to("cpu")
        img_pil = Image.open(img_path).convert("RGB")

        # Draw GT
        gt_overlay = draw_instances_on_image(img_pil, anns)

        # Draw predictions
        pred_img = img_pil.copy().convert("RGBA")
        draw = ImageDraw.Draw(pred_img)
        
        boxes = instances.pred_boxes.tensor.numpy() if instances.has("pred_boxes") else []
        scores = instances.scores.numpy() if instances.has("scores") else []
        classes = instances.pred_classes.numpy() if instances.has("pred_classes") else []
        masks = instances.pred_masks.numpy() if instances.has("pred_masks") else []

        num_kept = 0
        for j in range(len(scores)):
            if scores[j] < 0.3:
                continue
            num_kept += 1
            cat_id = int(classes[j])
            color = CLASS_COLORS.get(cat_id, (128, 128, 128))
            
            # Draw mask
            if len(masks) > j:
                mask = masks[j]
                mask_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                mask_rgba[mask] = color + (80,)
                mask_overlay = Image.fromarray(mask_rgba, "RGBA")
                pred_img = Image.alpha_composite(pred_img, mask_overlay)

            # Draw box
            draw = ImageDraw.Draw(pred_img)
            if len(boxes) > j:
                x1, y1, x2, y2 = boxes[j]
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        pred_img = pred_img.convert("RGB")

        # Create 3-panel: Original | GT | Prediction
        combined = Image.new("RGB", (256*3 + 20, 256 + 30), (255, 255, 255))
        combined.paste(img_pil, (0, 30))
        combined.paste(gt_overlay, (266, 30))
        combined.paste(pred_img, (532, 30))

        draw_combined = ImageDraw.Draw(combined)
        draw_combined.text((100, 5), "Original", fill=(0, 0, 0))
        draw_combined.text((330, 5), f"GT ({len(anns)})", fill=(0, 0, 0))
        draw_combined.text((580, 5), f"Ours ({num_kept})", fill=(0, 0, 0))

        out_path = OUTPUT_VIS_DIR / f"comparison_{i:02d}.png"
        combined.save(out_path)
        print(f"  Saved: {out_path} (GT:{len(anns)} nuclei, Pred:{num_kept} detections)")

    legend = create_legend()
    legend.save(OUTPUT_VIS_DIR / "legend.png")
    print(f"\nDone! Saved to: {OUTPUT_VIS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gt_only", "predict_and_visualize"],
                        default="gt_only",
                        help="gt_only: just show GT. predict_and_visualize: run model + compare.")
    parser.add_argument("--config", type=str,
                        default="configs/medical/maskdino_mambavision_pannuke_ours.yaml",
                        help="Config for model inference")
    parser.add_argument("--weights", type=str,
                        default="output/mambavision_pannuke_ours/model_final.pth",
                        help="Model weights path")
    parser.add_argument("--num-images", type=int, default=8)
    args = parser.parse_args()

    if args.mode == "gt_only":
        visualize_gt_only(num_images=args.num_images)
    else:
        run_inference_and_visualize(args.config, args.weights, num_images=args.num_images)
