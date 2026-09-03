"""Verify the encoder configuration and public ablation switches."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MED = ROOT / "MaskDINO" / "configs" / "medical"


def _load(path: Path) -> dict:
    try:
        import yaml
    except ImportError:
        pytest.skip("pyyaml is required")
    return yaml.safe_load(path.read_text())


def _encoder(cfg: dict):
    head = cfg["MODEL"]["SEM_SEG_HEAD"]
    return (
        list(head["DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES"]),
        bool(head["USE_SSM_ENCODER"]),
    )


def test_ssm_di_maskdino_uses_di_decoder_and_full_encoder():
    cfg = _load(
        ROOT
        / "DI-MaskDINO"
        / "configs"
        / "medical"
        / "ssm_di_maskdino_pannuke.yaml"
    )
    feats, mixer = _encoder(cfg)
    assert feats == ["res2", "res3", "res4", "res5"]
    assert mixer is True
    assert cfg["MODEL"]["MaskDINO"]["TRANSFORMER_DECODER_NAME"] == "DIMaskDINODecoder"


def test_final_pannuke_config_uses_four_levels_and_builder():
    cfg = _load(MED / "ssm_maskdino_pannuke.yaml")
    head = cfg["MODEL"]["SEM_SEG_HEAD"]
    expected = ["res2", "res3", "res4", "res5"]
    assert list(head["IN_FEATURES"]) == expected
    assert list(head["DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES"]) == expected
    assert head["NUM_FEATURE_LEVELS"] == 4
    assert head["TOTAL_NUM_FEATURE_LEVELS"] == 4
    assert head["USE_SSM_ENCODER"] is True
    assert cfg["MODEL"]["BACKBONE"]["NAME"] == "build_mambavision_backbone"
