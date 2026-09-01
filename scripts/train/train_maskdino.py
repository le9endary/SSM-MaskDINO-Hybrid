#!/usr/bin/env python3
"""Launch Mask DINO training from the public repo root."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "MaskDINO" / "train_net.py"
sys.path.insert(0, str(ROOT / "MaskDINO"))
sys.argv[0] = str(TRAIN)
runpy.run_path(str(TRAIN), run_name="__main__")
