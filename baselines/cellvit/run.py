#!/usr/bin/env python3
"""Run the CellViT-256 PanNuke comparison with the official implementation."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
REVISION = "05097e18e3d194a65121042f631b5753069f5ee3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate CellViT-256 on PanNuke")
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--cellvit-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--pretrained-encoder", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", default="model_best.pth")
    parser.add_argument("--split", choices=("a", "b", "c"), default="a")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("output/cellvit"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_command(args: argparse.Namespace, config: Path | None = None) -> list[str]:
    root = args.cellvit_root.resolve()
    if not (root / "cell_segmentation").is_dir():
        raise ValueError(f"CellViT source not found at {root}")
    if args.action == "train":
        if args.data_root is None or args.pretrained_encoder is None or config is None:
            raise ValueError("training requires --data-root and --pretrained-encoder")
        return [
            sys.executable,
            "cell_segmentation/run_cellvit.py",
            "--config",
            str(config),
            "--gpu",
            str(args.gpu),
        ]
    if args.run_dir is None:
        raise ValueError("evaluation requires --run-dir")
    return [
        sys.executable,
        "cell_segmentation/inference/inference_cellvit_experiment_pannuke.py",
        "--run_dir",
        str(args.run_dir.resolve()),
        "--checkpoint_name",
        args.checkpoint,
        "--gpu",
        str(args.gpu),
    ]


def main() -> int:
    args = parse_args()
    temporary_config: Path | None = None
    try:
        if args.action == "train" and args.data_root and args.pretrained_encoder:
            template = (HERE / "config.yaml").read_text()
            rendered = template.replace("__DATA_ROOT__", str(args.data_root.resolve()))
            rendered = rendered.replace(
                "__PRETRAINED_ENCODER__", str(args.pretrained_encoder.resolve())
            )
            folds = {"a": (0, 1, 2), "b": (1, 2, 0), "c": (2, 0, 1)}[args.split]
            output_dir = args.output_dir.resolve()
            (output_dir / "logs").mkdir(parents=True, exist_ok=True)
            (output_dir / "wandb").mkdir(parents=True, exist_ok=True)
            replacements = {
                "__OUTPUT_DIR__": str(output_dir),
                "__TRAIN_FOLD__": str(folds[0]),
                "__VAL_FOLD__": str(folds[1]),
                "__TEST_FOLD__": str(folds[2]),
                "__EPOCHS__": str(args.epochs),
                "__BATCH_SIZE__": str(args.batch_size),
            }
            for key, value in replacements.items():
                rendered = rendered.replace(key, value)
            handle = tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", prefix="cellvit_", delete=False
            )
            handle.write(rendered)
            handle.close()
            temporary_config = Path(handle.name)
        command = build_command(args, temporary_config)
        if args.dry_run:
            print(" ".join(command))
            return 0
        return subprocess.run(
            command, cwd=args.cellvit_root.resolve(), check=False
        ).returncode
    except ValueError as error:
        raise SystemExit(str(error)) from error
    finally:
        if temporary_config is not None:
            temporary_config.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
