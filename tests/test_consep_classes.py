"""CoNSeP HoVer-Net merge: raw types 1–7 → COCO ids 0–3."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "prepare_datasets"))

from convert_consep_official import CATEGORIES, RAW_TO_COCO


def test_consep_coco_ids():
    assert RAW_TO_COCO == {
        1: 0,
        2: 1,
        3: 2,
        4: 2,
        5: 3,
        6: 3,
        7: 3,
    }
    names = [c["name"] for c in CATEGORIES]
    assert names == ["miscellaneous", "inflammatory", "epithelial", "spindle"]
