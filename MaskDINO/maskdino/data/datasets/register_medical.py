"""
Auto-register PanNuke, MoNuSeg, CoNSeP, and Polyp datasets with Detectron2.

This module is imported at startup via maskdino/data/datasets/__init__.py.
It only registers datasets whose annotation files actually exist, so it is
safe to import even before the data is downloaded.
"""

import os
from pathlib import Path
from detectron2.data.datasets import register_coco_instances
from detectron2.data import MetadataCatalog

_MASKDINO_ROOT = Path(__file__).resolve().parents[3]
_env_root = os.environ.get("DATA_ROOT")
_DATA_ROOT = (
    Path(_env_root).expanduser().resolve()
    if _env_root
    else (_MASKDINO_ROOT.parent / "data").resolve()
)

_PANNUKE_ROOT  = _DATA_ROOT / "pannuke"
_MONUSAC_ROOT  = _DATA_ROOT / "monusac"
_MONUSEG_ROOT  = _DATA_ROOT / "monuseg"
_CONSEP_ROOT          = _DATA_ROOT / "consep"
_CONSEP_PATCHES_ROOT  = _DATA_ROOT / "consep_patches"
_POLYP_ROOT    = _DATA_ROOT / "polyp"
_BUSI_ROOT     = _DATA_ROOT / "busi"
_PANDENTAL_ROOT = _DATA_ROOT / "pandental"
_TNBCNUCLEI_ROOT = _DATA_ROOT / "tnbcnuclei"
_CELLNUCLEI_ROOT = _DATA_ROOT / "cellnuclei"


def _try_register(name, ann_file, img_dir, evaluator_type=None):
    if Path(ann_file).exists() and Path(img_dir).exists():
        try:
            register_coco_instances(name, {}, str(ann_file), str(img_dir))
            if evaluator_type is not None:
                # Override the default "coco" evaluator type set by register_coco_instances
                MetadataCatalog.get(name).set(evaluator_type=evaluator_type)
        except Exception:
            pass   # already registered (e.g. via register_pannuke.py)


# PanNuke (legacy single-holdout: train=fold1+2, test=fold3)
_try_register(
    "pannuke_train",
    _PANNUKE_ROOT / "annotations" / "train.json",
    _PANNUKE_ROOT / "images" / "train",
)
_try_register(
    "pannuke_test",
    _PANNUKE_ROOT / "annotations" / "test.json",
    _PANNUKE_ROOT / "images" / "test",
)

# PanNuke Warwick / LKCell-style 3-fold (train-1 / val-1 / test-1)
# Layout from data/convert_pannuke_3fold_warwick.py
_PANNUKE_3FOLD_ROOT = _DATA_ROOT / "pannuke_3fold"
_PANNUKE_3FOLD_IMG = _PANNUKE_3FOLD_ROOT / "images"
for _sid in ("a", "b", "c"):
    _ann = _PANNUKE_3FOLD_ROOT / "annotations" / f"split_{_sid}"
    for _role in ("train", "val", "test"):
        _try_register(
            f"pannuke_3fold_{_sid}_{_role}",
            _ann / f"{_role}.json",
            _PANNUKE_3FOLD_IMG,
        )

# MoNuSAC 2020
_try_register(
    "monusac_train",
    _MONUSAC_ROOT / "annotations" / "train.json",
    _MONUSAC_ROOT / "images" / "train",
)
_try_register(
    "monusac_test",
    _MONUSAC_ROOT / "annotations" / "test.json",
    _MONUSAC_ROOT / "images" / "test",
)
_try_register(
    "monusac_overfit",
    _MONUSAC_ROOT / "annotations" / "overfit.json",
    _MONUSAC_ROOT / "images" / "train",
)

# MoNuSeg (cross-dataset eval — register if present)
_try_register(
    "monuseg_test",
    _MONUSEG_ROOT / "annotations" / "test.json",
    _MONUSEG_ROOT / "images",
)

# CoNSeP HoVer-Net 256² patches (step=164) — primary training layout
_try_register(
    "consep_patches_train",
    _CONSEP_PATCHES_ROOT / "annotations" / "train.json",
    _CONSEP_PATCHES_ROOT / "images" / "train",
)
_try_register(
    "consep_patches_test",
    _CONSEP_PATCHES_ROOT / "annotations" / "test.json",
    _CONSEP_PATCHES_ROOT / "images" / "test",
)

# CoNSeP official HoVer-Net split (Train 27 / Test 14, 4-class merge)
# IMPORTANT: image_root must be the split folder (images/train or images/test).
# file_name in JSON is basename only (e.g. train_1.png) — do NOT point at a flat images/.
_try_register(
    "consep_train",
    _CONSEP_ROOT / "annotations" / "train.json",
    _CONSEP_ROOT / "images" / "train",
)
_try_register(
    "consep_test",
    _CONSEP_ROOT / "annotations" / "test.json",
    _CONSEP_ROOT / "images" / "test",
)

# ---------------------------------------------------------------------------
# Polyp datasets (for PolypSegTrack comparison)
# Training: Kvasir-SEG(900) + CVC-ClinicDB(550) + PolypDB + PolypGen combined
# Test: standard 5-dataset polyp benchmark
# ---------------------------------------------------------------------------
_POLYP_ANN = _POLYP_ROOT / "annotations"

_try_register(
    "polyp_pranet_train",           # 900 Kvasir + 550 ClinicDB = 1450 imgs (PraNet split)
    _POLYP_ANN / "pranet_train.json",
    _POLYP_ROOT,
    evaluator_type="polyp",
)
_try_register(
    "polyp_combined_train",
    _POLYP_ANN / "polyp_combined_train.json",
    _POLYP_ROOT,   # file_name in JSON are absolute paths; this root is ignored by detectron2 for absolute paths
    evaluator_type="polyp",
)

_try_register(
    "polyp_kvasir_test",
    _POLYP_ANN / "kvasir_test.json",
    _POLYP_ROOT / "test" / "kvasir_test" / "images",
    evaluator_type="polyp",
)
_try_register(
    "polyp_clinicdb_test",
    _POLYP_ANN / "clinicdb_test.json",
    _POLYP_ROOT / "test" / "clinicdb_test" / "images",
    evaluator_type="polyp",
)
_try_register(
    "polyp_colondb_test",
    _POLYP_ANN / "colondb_test.json",
    _POLYP_ROOT / "test" / "colondb" / "images",
    evaluator_type="polyp",
)
_try_register(
    "polyp_etis_test",
    _POLYP_ANN / "etis_test.json",
    _POLYP_ROOT / "test" / "etis" / "images",
    evaluator_type="polyp",
)
_try_register(
    "polyp_cvc300_test",
    _POLYP_ANN / "cvc300_test.json",
    _POLYP_ROOT / "test" / "cvc300" / "images",
    evaluator_type="polyp",
)

# BUSI (BusiMSBench) — breast ultrasound binary lesion segmentation
_BUSI_ANN = _BUSI_ROOT / "annotations"
for _split in ("train", "val", "test"):
    _try_register(
        f"busi_{_split}",
        _BUSI_ANN / f"{_split}.json",
        _BUSI_ROOT / "images" / _split,
        evaluator_type="polyp",
    )

# PandentalMSBench — dental X-ray tooth segmentation
_PANDENTAL_ANN = _PANDENTAL_ROOT / "annotations"
for _split in ("train", "val", "test"):
    _try_register(
        f"pandental_{_split}",
        _PANDENTAL_ANN / f"{_split}.json",
        _PANDENTAL_ROOT / "images" / _split,
        evaluator_type="polyp",
    )

# CellnucleiMSBench — fluorescence microscopy nucleus instance segmentation
_CELLNUCLEI_ANN = _CELLNUCLEI_ROOT / "annotations"
for _split in ("train", "val", "test"):
    _try_register(
        f"cellnuclei_{_split}",
        _CELLNUCLEI_ANN / f"{_split}.json",
        _CELLNUCLEI_ROOT / "images" / _split,
        evaluator_type="polyp",
    )

# TnbcnucleiMSBench — H&E nucleus instance segmentation
_TNBCNUCLEI_ANN = _TNBCNUCLEI_ROOT / "annotations"
for _split in ("train", "val", "test"):
    _try_register(
        f"tnbcnuclei_{_split}",
        _TNBCNUCLEI_ANN / f"{_split}.json",
        _TNBCNUCLEI_ROOT / "images" / _split,
        evaluator_type="polyp",
    )
