"""Synthetic PanNuke PQ primitives."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "pannuke_pq"))
from pq_core import binarize, get_fast_pq, remap_label


def test_perfect_match_pq_is_one():
    true = np.zeros((32, 32), dtype=np.int32)
    pred = np.zeros((32, 32), dtype=np.int32)
    true[4:16, 4:16] = 1
    pred[4:16, 4:16] = 1
    (dq, sq, pq), _ = get_fast_pq(remap_label(true), remap_label(pred))
    assert dq == pytest.approx(1.0, abs=1e-5)
    assert sq == pytest.approx(1.0, abs=1e-5)
    assert pq == pytest.approx(1.0, abs=1e-5)


def test_binarize_packs_channels():
    x = np.zeros((8, 8, 5), dtype=np.uint16)
    x[1:3, 1:3, 0] = 1
    x[5:7, 5:7, 4] = 2
    out = binarize(x)
    assert set(np.unique(out)) == {0, 1, 2}
