"""Verify the routing and mixer configurations used in the ablation study."""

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


def test_four_pannuke_ablations():
    cases = {
        "maskdino_mambavision_pannuke_baseline.yaml": (
            ["res3", "res4", "res5"],
            False,
        ),
        "maskdino_mambavision_pannuke_routed.yaml": (
            ["res2", "res3", "res4", "res5"],
            False,
        ),
        "maskdino_mambavision_pannuke_mixer_only.yaml": (
            ["res3", "res4", "res5"],
            True,
        ),
        "maskdino_mambavision_pannuke_ours.yaml": (
            ["res2", "res3", "res4", "res5"],
            True,
        ),
    }
    for name, expected in cases.items():
        assert _encoder(_load(MED / name)) == expected


def test_di_ours_uses_di_decoder_and_full_encoder():
    cfg = _load(
        ROOT
        / "DI-MaskDINO"
        / "configs"
        / "medical"
        / "dimaskdino_mambavision_pannuke_ours_di.yaml"
    )
    feats, mixer = _encoder(cfg)
    assert feats == ["res2", "res3", "res4", "res5"]
    assert mixer is True
    assert cfg["MODEL"]["MaskDINO"]["TRANSFORMER_DECODER_NAME"] == "DIMaskDINODecoder"


def test_res2_not_in_baseline_deformable_list():
    feats, _ = _encoder(_load(MED / "maskdino_mambavision_pannuke_baseline.yaml"))
    assert "res2" not in feats


def test_final_pannuke_config_uses_four_levels_and_builder():
    cfg = _load(MED / "maskdino_mambavision_pannuke_ours.yaml")
    head = cfg["MODEL"]["SEM_SEG_HEAD"]
    expected = ["res2", "res3", "res4", "res5"]
    assert list(head["IN_FEATURES"]) == expected
    assert list(head["DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES"]) == expected
    assert head["NUM_FEATURE_LEVELS"] == 4
    assert head["TOTAL_NUM_FEATURE_LEVELS"] == 4
    assert head["USE_SSM_ENCODER"] is True
    assert cfg["MODEL"]["BACKBONE"]["NAME"] == "build_mambavision_backbone"
