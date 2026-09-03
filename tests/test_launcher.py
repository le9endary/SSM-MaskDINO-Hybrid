from argparse import Namespace
from pathlib import Path

import pytest
import yaml

import run


def arguments(**changes):
    values = {
        "action": "train",
        "dataset": "pannuke",
        "decoder": "maskdino",
        "backbone": "mambavision",
        "routing": None,
        "ssm_mixer": None,
        "weights": None,
        "output_dir": None,
        "num_gpus": 1,
        "opts": [],
    }
    values.update(changes)
    return Namespace(**values)


@pytest.mark.parametrize("dataset", run.DATASETS)
def test_default_selects_ssm_maskdino_configuration(dataset):
    command, _ = run.build_command(arguments(dataset=dataset))
    config = Path(command[command.index("--config-file") + 1])
    assert config.is_file()
    assert "ssm_maskdino" in config.name or "ssm_di_maskdino" in config.name
    values = yaml.safe_load(config.read_text())
    head = values["MODEL"]["SEM_SEG_HEAD"]
    assert head["DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES"] == [
        "res2",
        "res3",
        "res4",
        "res5",
    ]
    assert head["USE_SSM_ENCODER"] is True


@pytest.mark.parametrize("dataset", run.DATASETS)
def test_di_decoder_is_available_for_each_dataset(dataset):
    command, _ = run.build_command(arguments(dataset=dataset, decoder="di-maskdino"))
    assert "DI-MaskDINO/train_net.py" in command[1]


@pytest.mark.parametrize("dataset", run.DATASETS)
@pytest.mark.parametrize("backbone", ("r50", "swin"))
def test_maskdino_baselines_are_available_for_each_dataset(dataset, backbone):
    command, _ = run.build_command(arguments(dataset=dataset, backbone=backbone))
    config = Path(command[command.index("--config-file") + 1])
    assert config.is_file()

def test_hybrid_backbone_alias_selects_ssm_maskdino():
    command, _ = run.build_command(arguments(backbone="hybrid"))
    config = Path(command[command.index("--config-file") + 1])
    assert config.name == "ssm_maskdino_pannuke.yaml"


def test_component_switches_become_detectron_overrides():
    command, _ = run.build_command(arguments(routing=False, ssm_mixer=False))
    joined = " ".join(command)
    assert '["res3","res4","res5"]' in joined
    assert "MODEL.SEM_SEG_HEAD.USE_SSM_ENCODER false" in joined


def test_evaluation_requires_weights():
    with pytest.raises(ValueError, match="weights"):
        run.build_command(arguments(action="evaluate"))


def test_swin_di_combination_is_rejected():
    with pytest.raises(ValueError, match="Swin"):
        run.build_command(arguments(decoder="di-maskdino", backbone="swin"))
