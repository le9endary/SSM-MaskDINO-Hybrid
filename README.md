# SSM-MaskDINO-Hybrid

Hybrid SSM-Transformer MaskDINO with high-resolution feature routing and
bidirectional state-space mixing for joint medical object detection and
instance segmentation.

## Overview

SSM-MaskDINO-Hybrid extends Mask DINO and DI-MaskDINO with our medical pixel
encoder. It routes the finest hierarchical feature map into deformable
multi-scale encoding and applies bidirectional state-space mixing after
deformable attention. The architecture jointly predicts object classes,
bounding boxes, and instance masks.

The code supports PanNuke, CoNSeP, BUSI, and Cellnuclei. The default command
uses the hybrid backbone, high-resolution feature routing, the bidirectional
SSM mixer, and the Mask DINO decoder. ResNet-50, Swin-T, DI-MaskDINO, and
component ablations are selected through command-line arguments.

## Repository layout

```text
MaskDINO/                 Mask DINO and our medical encoder
DI-MaskDINO/              DI-MaskDINO and our medical encoder
baselines/cellvit/        CellViT-256 PanNuke comparison
tools/prepare_datasets/   dataset conversion and validation
tools/evaluation/         medical instance-segmentation metrics
tools/pannuke_pq/         PanNuke mPQ and bPQ evaluation
run.py                    unified training and evaluation interface
tests/                    release and metric tests
docs/                     architecture and experiment details
```

## Installation

The experiments used Python 3.10.12, PyTorch 2.9.1 with CUDA 12.8,
torchvision 0.24.1, Detectron2 0.6, and NumPy 2.2.6.

```bash
conda create -n ssm-maskdino python=3.10 -y
conda activate ssm-maskdino
# Install the PyTorch build appropriate for the local CUDA toolkit.
pip install -U opencv-python
pip install git+https://github.com/facebookresearch/detectron2.git
pip install git+https://github.com/cocodataset/panopticapi.git
pip install -r requirements.txt
pip install mambavision

cd MaskDINO/maskdino/modeling/pixel_decoder/ops
sh make.sh
cd ../../../../../DI-MaskDINO/dimaskdino/modeling/pixel_decoder/ops
sh make.sh
cd ../../../../../
```

`CUDA_HOME` must identify the CUDA toolkit used to compile multi-scale
deformable attention.

## Data preparation

Set `DATA_ROOT` to the directory containing the converted datasets. The local
`data/` directory is used when this variable is not set.

```bash
export DATA_ROOT=/path/to/datasets

python tools/prepare_datasets/convert_pannuke_hf.py
python tools/prepare_datasets/convert_pannuke_3fold_warwick.py
python tools/prepare_datasets/convert_consep_official.py --raw-root /path/to/CoNSeP
python tools/prepare_datasets/convert_consep_patches.py --raw-root /path/to/CoNSeP
python tools/prepare_datasets/convert_busi_medsegbench.py
python tools/prepare_datasets/convert_cellnuclei_medsegbench.py
python tools/prepare_datasets/validate_consep.py
```

The expected directory layout and source-data requirements are described in
[`data/README.md`](data/README.md).

## Training

Select the dataset; all architecture arguments are optional. These commands
train SSM-MaskDINO with our default encoder:

```bash
python run.py train --dataset pannuke
python run.py train --dataset consep
python run.py train --dataset busi
python run.py train --dataset cellnuclei
```

The same interface exposes the decoder, backbone, and encoder components:

```bash
# Our encoder with the DI-MaskDINO decoder
python run.py train --dataset pannuke --decoder di-maskdino

# Mask DINO baselines
python run.py train --dataset pannuke --backbone r50
python run.py train --dataset pannuke --backbone swin

# Component ablations of our hybrid encoder
python run.py train --dataset pannuke --no-routing --no-ssm-mixer
python run.py train --dataset pannuke --routing --no-ssm-mixer
python run.py train --dataset pannuke --no-routing --ssm-mixer
```

Additional Detectron2 settings may be supplied after `--opts`, for example:

```bash
python run.py train --dataset pannuke --opts SOLVER.IMS_PER_BATCH 2
```

## Evaluation

Evaluation uses the same dataset and architecture arguments as training:

```bash
python run.py evaluate --dataset pannuke --weights /path/to/model_final.pth
python run.py evaluate --dataset consep --weights /path/to/model_final.pth
python run.py evaluate --dataset busi --weights /path/to/model_final.pth
python run.py evaluate --dataset cellnuclei --weights /path/to/model_final.pth
```

The model evaluation reports COCO box and mask AP. Dataset-specific analyses
are available as follows:

```bash
# Merged-mask Dice and IoU for BUSI or Cellnuclei
python tools/evaluation/eval_medical_instance_metrics.py \
  --gt "$DATA_ROOT/busi/annotations/test.json" \
  --pred output/coco_instances_results.json \
  --dataset busi --score-thresh 0.5

# CoNSeP full-tile metrics
python MaskDINO/tools/run_official_consep_eval.py

# PanNuke mPQ and bPQ
python tools/pannuke_pq/export_gt_fold3.py \
  --coco-json "$DATA_ROOT/pannuke/annotations/test.json" --out-dir gt_fold3
python tools/pannuke_pq/convert_preds.py \
  --preds coco_instances_results.json \
  --coco-gt "$DATA_ROOT/pannuke/annotations/test.json" --out pred_masks.npy
python tools/pannuke_pq/evaluate_pq.py \
  --pred-masks pred_masks.npy --true-dir gt_fold3 --out-dir pq_metrics
```

## CellViT comparison

The PanNuke comparison uses the official CellViT implementation and its
ViT256 encoder weights. Setup, training, and evaluation commands are provided
in [`baselines/cellvit/README.md`](baselines/cellvit/README.md). CellViT is
kept external because it is distributed under a separate license.

## Reproducibility

The YAML files under each model package are internal experiment presets used
by `run.py`. The public interface selects them from the dataset, decoder, and
backbone arguments, then applies any component overrides. Exact manuscript
settings and result mappings are recorded in [`docs/CONFIGS.md`](docs/CONFIGS.md).

Run the release tests with:

```bash
python -m pytest tests -q
```

## License and citation

This repository is released under the Apache License 2.0. See `LICENSE`,
`NOTICE`, and `CITATION.cff`. Mask DINO, DI-MaskDINO, Detectron2,
MambaVision, CellViT, and the datasets retain their respective licenses and
should be cited when used.
