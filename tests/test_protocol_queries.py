"""Verify object-query counts used by the experiment configurations."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict:
    try:
        import yaml
    except ImportError:
        pytest.skip("pyyaml is required")
    return yaml.safe_load(path.read_text())


def test_query_counts():
    cases = [
        (
            ROOT / "MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml",
            200,
            None,
        ),
        (
            ROOT / "MaskDINO/configs/medical/consep/maskdino_mambavision_consep_ours.yaml",
            200,
            None,
        ),
        (
            ROOT / "MaskDINO/configs/medical/maskdino_mambavision_busi_ours.yaml",
            200,
            None,
        ),
        (
            ROOT / "MaskDINO/configs/medical/maskdino_mambavision_cellnuclei_ours.yaml",
            350,
            None,
        ),
        (
            ROOT / "DI-MaskDINO/configs/medical/dimaskdino_mambavision_pannuke_ours_di.yaml",
            200,
            400,
        ),
        (
            ROOT / "DI-MaskDINO/configs/medical/dimaskdino_mambavision_cellnuclei_ours_di.yaml",
            350,
            700,
        ),
    ]
    for path, queries, first in cases:
        cfg = _load(path)["MODEL"]["MaskDINO"]
        assert cfg["NUM_OBJECT_QUERIES"] == queries, path.name
        if first is not None:
            assert cfg["FIRST_SELECTED_QUERIES"] == first, path.name
