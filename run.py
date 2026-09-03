#!/usr/bin/env python3
"""Train or evaluate the medical instance-segmentation models."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASETS = ("pannuke", "consep", "busi", "cellnuclei")


def _normalize_backbone(backbone: str) -> str:
    if backbone == "hybrid":
        return "mambavision"
    return backbone


def _config_path(dataset: str, decoder: str, backbone: str) -> Path:
    backbone = _normalize_backbone(backbone)
    if decoder == "di-maskdino":
        base = ROOT / "DI-MaskDINO" / "configs" / "medical"
        if backbone == "mambavision":
            name = f"ssm_di_maskdino_{dataset}.yaml"
        elif backbone == "r50":
            name = f"dimaskdino_R50_{dataset}_30ep.yaml"
        else:
            raise ValueError("DI-MaskDINO does not include a Swin-T preset")
        return base / name

    base = ROOT / "MaskDINO" / "configs" / "medical"
    if dataset == "consep":
        base /= "consep"
    if backbone == "mambavision":
        name = f"ssm_maskdino_{dataset}.yaml"
    elif backbone == "r50":
        name = f"maskdino_R50_{dataset}_30ep.yaml"
    else:
        name = f"maskdino_swinT_{dataset}_30ep.yaml"
    return base / name


def _feature_overrides(enabled: bool) -> list[str]:
    features = '["res2","res3","res4","res5"]' if enabled else '["res3","res4","res5"]'
    levels = "4" if enabled else "3"
    return [
        "MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES",
        features,
        "MODEL.SEM_SEG_HEAD.NUM_FEATURE_LEVELS",
        levels,
        "MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS",
        levels,
    ]


def build_command(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    config = _config_path(args.dataset, args.decoder, args.backbone)
    if not config.is_file():
        raise ValueError(
            f"No {args.backbone} {args.decoder} preset is available for {args.dataset}"
        )

    package = "DI-MaskDINO" if args.decoder == "di-maskdino" else "MaskDINO"
    command = [
        sys.executable,
        str(ROOT / package / "train_net.py"),
        "--num-gpus",
        str(args.num_gpus),
        "--config-file",
        str(config),
    ]
    if args.action == "evaluate":
        if not args.weights:
            raise ValueError("--weights is required for evaluation")
        command.extend(["--eval-only", "MODEL.WEIGHTS", args.weights])

    overrides: list[str] = []
    if args.routing is not None:
        overrides.extend(_feature_overrides(args.routing))
    if args.ssm_mixer is not None:
        overrides.extend(
            ["MODEL.SEM_SEG_HEAD.USE_SSM_ENCODER", str(args.ssm_mixer).lower()]
        )
    if args.output_dir:
        overrides.extend(["OUTPUT_DIR", args.output_dir])
    overrides.extend(args.opts)
    command.extend(overrides)

    env = os.environ.copy()
    env.setdefault("DATA_ROOT", str(ROOT / "data"))
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(ROOT / package), env.get("PYTHONPATH", "")) if value
    )
    return command, env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train or evaluate SSM-MaskDINO. The default encoder is "
            "MambaVision-T with high-resolution routing and bidirectional SSM mixing."
        )
    )
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--dataset", choices=DATASETS, default="pannuke")
    parser.add_argument(
        "--decoder", choices=("maskdino", "di-maskdino"), default="maskdino"
    )
    parser.add_argument(
        "--backbone",
        choices=("mambavision", "hybrid", "r50", "swin"),
        default="mambavision",
        help="mambavision = MambaVision-T encoder (SSM-MaskDINO); hybrid is a deprecated alias",
    )
    parser.add_argument(
        "--routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable or disable high-resolution feature routing",
    )
    parser.add_argument(
        "--ssm-mixer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable or disable bidirectional SSM mixing",
    )
    parser.add_argument("--weights", help="checkpoint used by the evaluate action")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="additional Detectron2 configuration overrides",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        command, env = build_command(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if args.dry_run:
        print(" ".join(command))
        return 0
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
