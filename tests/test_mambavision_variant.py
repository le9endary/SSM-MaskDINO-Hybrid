"""MambaVision backbone is restricted to the T (Tiny) variant."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from mambavision_variant import DEFAULT_MAMBAVISION_VARIANT, normalize_mambavision_variant


@pytest.mark.parametrize("variant", ("T", "t", "Tiny", "TINY"))
def test_accepts_mambavision_t_aliases(variant):
    assert normalize_mambavision_variant(variant) == DEFAULT_MAMBAVISION_VARIANT


@pytest.mark.parametrize("variant", ("S", "B", "L", "small", "base", "large"))
def test_rejects_other_mambavision_sizes(variant):
    with pytest.raises(ValueError, match="MambaVision-T only"):
        normalize_mambavision_variant(variant)


def test_ssm_configs_declare_mambavision_t():
    import yaml

    configs = list((ROOT / "MaskDINO/configs/medical").rglob("ssm_maskdino_*.yaml"))
    configs += list((ROOT / "DI-MaskDINO/configs/medical").glob("ssm_di_maskdino_*.yaml"))
    for path in configs:
        variant = yaml.safe_load(path.read_text())["MODEL"]["BACKBONE"]["MAMBAVISION_VARIANT"]
        assert variant.upper() in {"T", "TINY"}, path.name
