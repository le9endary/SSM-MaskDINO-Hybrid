"""PanNuke class ids are 0-based: Neoplastic=0 ... Epithelial=4."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "pannuke_pq"))
from pq_core import CLASS_NAMES


def test_pannuke_class_order():
    assert CLASS_NAMES == [
        "Neoplastic",
        "Inflammatory",
        "Connective",
        "Dead",
        "Epithelial",
    ]


def test_zero_based_channel_is_class_id():
    mapping = {name: i for i, name in enumerate(CLASS_NAMES)}
    assert mapping["Neoplastic"] == 0
    assert mapping["Epithelial"] == 4
