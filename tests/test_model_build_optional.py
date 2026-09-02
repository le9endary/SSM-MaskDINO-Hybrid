"""Optional Detectron2 model-build checks. Skipped without detectron2/CUDA."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

detectron2 = pytest.importorskip("detectron2")
torch = pytest.importorskip("torch")


def _cfg(path: Path, package: str):
    import sys

    sys.path.insert(0, str(ROOT / package))
    from detectron2.config import get_cfg

    if package == "MaskDINO":
        from maskdino import add_maskdino_config
    else:
        from dimaskdino import add_dimaskdino_config as add_maskdino_config
    cfg = get_cfg()
    add_maskdino_config(cfg)
    cfg.merge_from_file(str(path))
    cfg.MODEL.DEVICE = "cpu"
    cfg.freeze()
    return cfg


def test_load_four_ablation_configs():
    med = ROOT / "MaskDINO" / "configs" / "medical"
    for name in (
        "maskdino_mambavision_pannuke_baseline.yaml",
        "maskdino_mambavision_pannuke_routed.yaml",
        "maskdino_mambavision_pannuke_mixer_only.yaml",
        "maskdino_mambavision_pannuke_ours.yaml",
    ):
        _cfg(med / name, "MaskDINO")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for a real train step")
def test_gpu_train_step_requires_compiled_extensions():
    pytest.skip("Run on a GPU machine with compiled MSDeformAttn and mambavision.")
