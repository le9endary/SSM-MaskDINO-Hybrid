#!/usr/bin/env python3
"""
Register PanNuke (and optionally MoNuSeg / CoNSeP) with Detectron2.

Run this script BEFORE training to make datasets known to Detectron2's catalog.
It is also imported automatically by train_net.py if you add:
    from register_pannuke import *   (or just run it beforehand)

Usage:
    export DATA_ROOT=/path/to/datasets
    python MaskDINO/register_pannuke.py

    # To also register cross-eval datasets (after converting them):
    python register_pannuke.py --monuseg --consep
"""

import os
import argparse
from pathlib import Path
from detectron2.data.datasets import register_coco_instances

_env = os.environ.get("DATA_ROOT")
_DATA_ROOT = (
    Path(_env).expanduser().resolve()
    if _env
    else Path(__file__).resolve().parents[1] / "data"
)
PANNUKE_ROOT = _DATA_ROOT / "pannuke"
MONUSEG_ROOT = _DATA_ROOT / "monuseg"
CONSEP_ROOT = _DATA_ROOT / "consep"


def register_pannuke():
    train_json = PANNUKE_ROOT / "annotations" / "train.json"
    test_json  = PANNUKE_ROOT / "annotations" / "test.json"
    train_imgs = PANNUKE_ROOT / "images" / "train"
    test_imgs  = PANNUKE_ROOT / "images" / "test"

    _check_exists(train_json, "PanNuke train annotations")
    _check_exists(test_json,  "PanNuke test annotations")
    _check_exists(train_imgs, "PanNuke train images")
    _check_exists(test_imgs,  "PanNuke test images")

    register_coco_instances("pannuke_train", {}, str(train_json), str(train_imgs))
    register_coco_instances("pannuke_test",  {}, str(test_json),  str(test_imgs))
    print(f"[register_pannuke] Registered pannuke_train + pannuke_test")

    _print_dataset_stats("pannuke_train")
    _print_dataset_stats("pannuke_test")


def register_monuseg():
    test_json = MONUSEG_ROOT / "annotations" / "test.json"
    test_imgs = MONUSEG_ROOT / "images"
    _check_exists(test_json, "MoNuSeg test annotations")
    _check_exists(test_imgs, "MoNuSeg images")
    register_coco_instances("monuseg_test", {}, str(test_json), str(test_imgs))
    print(f"[register_pannuke] Registered monuseg_test")
    _print_dataset_stats("monuseg_test")


def register_consep():
    # Fixed: image_root must be split-specific (file_name is basename only).
    train_json = CONSEP_ROOT / "annotations" / "train.json"
    test_json = CONSEP_ROOT / "annotations" / "test.json"
    train_imgs = CONSEP_ROOT / "images" / "train"
    test_imgs = CONSEP_ROOT / "images" / "test"
    _check_exists(train_json, "CoNSeP train annotations")
    _check_exists(test_json, "CoNSeP test annotations")
    _check_exists(train_imgs, "CoNSeP train images")
    _check_exists(test_imgs, "CoNSeP test images")
    register_coco_instances("consep_train", {}, str(train_json), str(train_imgs))
    register_coco_instances("consep_test", {}, str(test_json), str(test_imgs))
    print(f"[register_pannuke] Registered consep_train + consep_test")
    _print_dataset_stats("consep_train")
    _print_dataset_stats("consep_test")


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _check_exists(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found at: {path}\n"
            "Set DATA_ROOT or run tools/prepare_datasets/convert_pannuke_hf.py first."
        )


def _print_dataset_stats(dataset_name: str):
    from detectron2.data import DatasetCatalog
    try:
        dataset = DatasetCatalog.get(dataset_name)
        print(f"  {dataset_name}: {len(dataset)} images")
        if dataset:
            sample = dataset[0]
            anns = sample.get("annotations", [])
            print(f"  Sample keys   : {list(sample.keys())}")
            print(f"  Sample #anns  : {len(anns)}")
    except Exception as e:
        print(f"  [warn] Could not load {dataset_name}: {e}")


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--monuseg", action="store_true",
                        help="Also register monuseg_test")
    parser.add_argument("--consep", action="store_true",
                        help="Also register consep_test")
    args = parser.parse_args()

    register_pannuke()

    if args.monuseg:
        register_monuseg()

    if args.consep:
        register_consep()

    print("\nAll datasets registered successfully.")
