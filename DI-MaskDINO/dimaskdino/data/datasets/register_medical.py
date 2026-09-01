"""
Auto-register PanNuke, BUSI, and Cellnuclei datasets with Detectron2.

Imported at startup via dimaskdino/data/datasets/__init__.py.
Only registers datasets whose annotation files exist.
"""

import os
from pathlib import Path

from detectron2.data import MetadataCatalog
from detectron2.data.datasets import register_coco_instances

_DIMASKDINO_ROOT = Path(__file__).resolve().parents[3]
_env_root = os.environ.get("DATA_ROOT")
_DATA_ROOT = (
    Path(_env_root).expanduser().resolve()
    if _env_root
    else (_DIMASKDINO_ROOT.parent / "data").resolve()
)


def _try_register(name, ann_file, img_dir, evaluator_type=None):
    if Path(ann_file).exists() and Path(img_dir).exists():
        try:
            register_coco_instances(name, {}, str(ann_file), str(img_dir))
            if evaluator_type is not None:
                MetadataCatalog.get(name).set(evaluator_type=evaluator_type)
        except Exception:
            pass


# PanNuke
_pannuke = _DATA_ROOT / "pannuke"
_try_register(
    "pannuke_train",
    _pannuke / "annotations" / "train.json",
    _pannuke / "images" / "train",
)
_try_register(
    "pannuke_test",
    _pannuke / "annotations" / "test.json",
    _pannuke / "images" / "test",
)

# PanNuke Warwick / LKCell-style 3-fold
_pannuke_3fold = _DATA_ROOT / "pannuke_3fold"
_pannuke_3fold_img = _pannuke_3fold / "images"
for _sid in ("a", "b", "c"):
    _ann = _pannuke_3fold / "annotations" / f"split_{_sid}"
    for _role in ("train", "val", "test"):
        _try_register(
            f"pannuke_3fold_{_sid}_{_role}",
            _ann / f"{_role}.json",
            _pannuke_3fold_img,
        )

# BUSI (BusiMSBench)
_busi = _DATA_ROOT / "busi"
_busi_ann = _busi / "annotations"
for _split in ("train", "val", "test"):
    _try_register(
        f"busi_{_split}",
        _busi_ann / f"{_split}.json",
        _busi / "images" / _split,
        evaluator_type="polyp",
    )

# CellnucleiMSBench
_cellnuclei = _DATA_ROOT / "cellnuclei"
_cellnuclei_ann = _cellnuclei / "annotations"
for _split in ("train", "val", "test"):
    _try_register(
        f"cellnuclei_{_split}",
        _cellnuclei_ann / f"{_split}.json",
        _cellnuclei / "images" / _split,
        evaluator_type="polyp",
    )

# CoNSeP HoVer-Net 256² patches (step=164)
_consep_patches = _DATA_ROOT / "consep_patches"
_try_register(
    "consep_patches_train",
    _consep_patches / "annotations" / "train.json",
    _consep_patches / "images" / "train",
)
_try_register(
    "consep_patches_test",
    _consep_patches / "annotations" / "test.json",
    _consep_patches / "images" / "test",
)

_consep = _DATA_ROOT / "consep"
_try_register(
    "consep_train",
    _consep / "annotations" / "train.json",
    _consep / "images" / "train",
)
_try_register(
    "consep_test",
    _consep / "annotations" / "test.json",
    _consep / "images" / "test",
)
