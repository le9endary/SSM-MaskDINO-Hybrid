# SSM-MaskDINO-Hybrid

Hybrid SSM-Transformer MaskDINO with high-resolution feature routing and
bidirectional state-space mixing for joint medical object detection and
instance segmentation.

## Overview

SSM-MaskDINO-Hybrid extends the pixel encoder of Mask DINO and DI-MaskDINO
with two complementary components:

1. **High-resolution feature routing** supplies the finest hierarchical
   feature map to deformable multi-scale encoding, giving the query decoder
   access to detailed spatial evidence for small and overlapping objects.
2. **Bidirectional state-space mixing** follows deformable attention in each
   of the six pixel-encoder layers, propagating context across the complete
   multi-scale token sequence in both directions.

The implementation is backbone-configurable. The supplied experiments use a
hybrid CNN-SSM-Transformer encoder, with ResNet-50 and Swin-T configurations
provided for comparison. Both the standard Mask DINO decoder and the
DI-MaskDINO decoder are supported.

The repository includes training and evaluation configurations for PanNuke,
CoNSeP, BUSI, and Cellnuclei, together with dataset conversion, COCO AP,
Dice/IoU, and PanNuke PQ evaluation tools.

## Repository layout

```
MaskDINO/                 # standard Mask DINO decoder + our encoder
DI-MaskDINO/              # DI decoder + the same encoder
tools/
  prepare_datasets/       # PanNuke, CoNSeP, BUSI, Cellnuclei converters
  evaluation/             # COCO AP helpers and Dice/IoU metrics
  pannuke_pq/             # PanNuke mPQ / bPQ conversion and evaluation
  repo_paths.py           # DATA_ROOT resolution
scripts/train/            # convenience launchers
scripts/evaluate/
tests/
docs/
data/                     # local dataset root; images are not committed
```

Upstream Mask DINO and DI-MaskDINO packages are kept intact. Medical
registration reads dataset locations from `DATA_ROOT`.

## Configuration switches

| Switch | Config key | Off | On |
|---|---|---|---|
| Decoder | `MODEL.MaskDINO.TRANSFORMER_DECODER_NAME` | `MaskDINODecoder` (MaskDINO/) | `DIMaskDINODecoder` (DI-MaskDINO/) |
| Backbone | `MODEL.BACKBONE.NAME` | ResNet-50 / Swin-T baselines | `build_mambavision_backbone` |
| High-resolution routing | `MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES` | `["res3","res4","res5"]` | `["res2","res3","res4","res5"]` |
| Bidirectional SSM mixer | `MODEL.SEM_SEG_HEAD.USE_SSM_ENCODER` | `false` | `true` |

The intended four-level PanNuke Mask DINO ablation matrix is:

| Config | Routing | Mixer |
|---|---|---|
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_baseline.yaml` | off | off |
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_routed.yaml` | on | off |
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_mixer_only.yaml` | off | on |
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml` | on | on |

The final SSM-MaskDINO configuration uses `res2` through `res5` and enables
the bidirectional mixer in all six pixel-encoder layers:

`MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml`

## Experiment configurations

| Dataset | Mask DINO baselines | SSM-MaskDINO | DI-MaskDINO baseline | SSM-DI-MaskDINO |
|---|---|---|---|---|
| PanNuke | `maskdino_{R50,swinT}_pannuke_30ep.yaml` | `maskdino_mambavision_pannuke_ours.yaml` | `dimaskdino_R50_pannuke_30ep.yaml` | `dimaskdino_mambavision_pannuke_ours_di.yaml` |
| CoNSeP | `consep/maskdino_{R50,swinT}_consep_30ep.yaml` | `consep/maskdino_mambavision_consep_ours.yaml` | `dimaskdino_R50_consep_30ep.yaml` | `dimaskdino_mambavision_consep_ours_di.yaml` |
| BUSI | `maskdino_{R50,swinT}_busi_30ep.yaml` | `maskdino_mambavision_busi_ours.yaml` | `dimaskdino_R50_busi_30ep.yaml` | `dimaskdino_mambavision_busi_ours_di.yaml` |
| Cellnuclei | `maskdino_{R50,swinT}_cellnuclei_30ep.yaml` | `maskdino_mambavision_cellnuclei_ours.yaml` | `dimaskdino_R50_cellnuclei_30ep.yaml` | `dimaskdino_mambavision_cellnuclei_ours_di.yaml` |

Mask DINO configurations are under `MaskDINO/configs/medical/`; DI-MaskDINO
configurations are under `DI-MaskDINO/configs/medical/`. See
`docs/CONFIGS.md` for the mapping between manuscript tables and configuration
files.

## Installation

The experiments used Python 3.10.12, PyTorch 2.9.1+cu128, torchvision
0.24.1+cu128, Detectron2 0.6, CUDA 12.8, and NumPy 2.2.6. Other
compatible versions may work but have not been checked for checkpoint parity.

Python 3.10 and a CUDA GPU are recommended. PyTorch, CUDA, and Detectron2 must
be mutually compatible.

```bash
conda create -n ssm-maskdino python=3.10 -y
conda activate ssm-maskdino
# install PyTorch from https://pytorch.org for your CUDA version
pip install -U opencv-python
pip install git+https://github.com/facebookresearch/detectron2.git
pip install git+https://github.com/cocodataset/panopticapi.git
pip install -r requirements.txt
pip install mambavision
```

Compile Multi-Scale Deformable Attention (required):

```bash
cd MaskDINO/maskdino/modeling/pixel_decoder/ops
sh make.sh
cd ../../../../../DI-MaskDINO/dimaskdino/modeling/pixel_decoder/ops
sh make.sh
```

`CUDA_HOME` must point at your CUDA toolkit.

## Data

Set `DATA_ROOT` to a directory that will contain converted datasets. If unset,
`<repo>/data` is used.

```bash
export DATA_ROOT=/path/to/datasets
```

Expected layout after conversion:

```
$DATA_ROOT/
  pannuke/{annotations,images}/{train,test}
  pannuke_3fold/{annotations/split_{a,b,c},images/fold{1,2,3}}
  consep/{annotations,images}/{train,test}
  consep_patches/{annotations,images}/{train,test}
  busi/{annotations,images}/{train,val,test}
  cellnuclei/{annotations,images}/{train,val,test}
```

Converters (fail with a clear message if the raw source is missing):

```bash
python tools/prepare_datasets/convert_pannuke_hf.py
python tools/prepare_datasets/convert_pannuke_3fold_warwick.py
python tools/prepare_datasets/convert_consep_official.py --raw-root /path/to/CoNSeP
python tools/prepare_datasets/convert_consep_patches.py --raw-root /path/to/CoNSeP
python tools/prepare_datasets/convert_busi_medsegbench.py
python tools/prepare_datasets/convert_cellnuclei_medsegbench.py
python tools/prepare_datasets/validate_consep.py
```

- PanNuke: HuggingFace parquet under `$DATA_ROOT/pannuke_raw/...` (RationAI/PanNuke).
  Fixed split is fold 1+2 train / fold 3 test.
- CoNSeP: official Warwick Train/Test tiles. Patch AP uses 256×256 patches with
  stride 164.
- BUSI / Cellnuclei: MedSegBench `.npz` files in `~/.medsegbench/`.

## Training

One GPU. The common proposed-model settings are 256×256, batch size 4, AdamW
1e-4, weight decay 0.05, denoising off, and 200 queries (350 on Cellnuclei).
The hybrid backbone is fine-tuned with a learning-rate multiplier of 0.1.

```bash
export DATA_ROOT=/path/to/datasets
export PYTHONPATH="$PWD/MaskDINO:$PYTHONPATH"

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/consep/maskdino_mambavision_consep_ours.yaml

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_busi_ours.yaml

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_cellnuclei_ours.yaml
```

Use the same launcher with any configuration listed above:

```bash
scripts/train/train.sh \
  DI-MaskDINO/configs/medical/dimaskdino_mambavision_pannuke_ours_di.yaml
```

`scripts/train/train.sh` wraps the same commands.

## Evaluation

COCO box AP and mask AP (Detectron2 `COCOEvaluator`). No 0.5 score cutoff;
top-K detections are used (`TEST.DETECTIONS_PER_IMAGE`).

```bash
python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml \
  --eval-only MODEL.WEIGHTS /path/to/model_final.pth
```

BUSI and Cellnuclei also report merged-mask Dice / IoU at score 0.5:

```bash
python tools/evaluation/eval_medical_instance_metrics.py \
  --gt $DATA_ROOT/busi/annotations/test.json \
  --pred output/coco_instances_results.json \
  --dataset busi --score-thresh 0.5
```

CoNSeP full-tile HoVer-Net metrics (14 test tiles, score 0.3, greedy merge):

```bash
python MaskDINO/tools/run_official_consep_eval.py
```

PanNuke mPQ / bPQ from COCO predictions (fixed converter; class ids 0–4):

```bash
python tools/pannuke_pq/export_gt_fold3.py \
  --coco-json $DATA_ROOT/pannuke/annotations/test.json \
  --out-dir gt_fold3
python tools/pannuke_pq/convert_preds.py \
  --preds coco_instances_results.json \
  --coco-gt $DATA_ROOT/pannuke/annotations/test.json \
  --out pred_masks.npy
python tools/pannuke_pq/evaluate_pq.py \
  --pred-masks pred_masks.npy \
  --true-dir gt_fold3 \
  --out-dir pq_metrics
```

The conversion uses zero-based PanNuke class identifiers, retains the top 100
ranked detections per image, and resolves overlaps in favor of the
higher-scoring mask.

## Tests

```bash
python -m pytest tests -q
```

Unit tests cover ablation flags, class-id mapping, DATA_ROOT, mask NMS,
minimum area, and a secret/path scan. Full model build, GPU train-step, and
checkpoint bitwise checks require Detectron2 + CUDA and are skipped when those
packages are absent.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`. This repository includes
modified Mask DINO (IDEA Research), DI-MaskDINO, Detectron2-based training
code, and MambaVision wrappers.

## Citation

See `CITATION.cff`. Please also cite Mask DINO, DI-MaskDINO, Detectron2,
MambaVision, and the datasets you use.
