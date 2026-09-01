# SSM-MaskDINO

Public training and evaluation code for **SSM-MaskDINO** and **SSM-DI-MaskDINO**:
a Mask DINO / DI-MaskDINO instance segmenter with a **MambaVision-T** hybrid
backbone, **high-resolution feature routing**, and **bidirectional SSM mixing**
in the pixel encoder.

This repository packages the research implementation used in the study. It
does not introduce a new backbone. MambaVision-T is the selected public hybrid
encoder. Our encoder-side changes are:

1. High-resolution routing of `res2` into deformable multi-scale encoding
   (`res2, res3, res4, res5` instead of `res3, res4, res5`).
2. Bidirectional SSM mixing after deformable attention in all six pixel-encoder
   layers (`USE_SSM_ENCODER`).

DI-MaskDINO is an optional decoder (`TRANSFORMER_DECODER_NAME: DIMaskDINODecoder`).

## Status

- Code, configs, dataset converters, and evaluation tools are included.
- Checkpoints are **not** committed. Link them externally when you release
  weights.
- CPU tests pass. Model construction, training, inference, and checkpoint
  parity still require validation in the documented CUDA environment.
- Only results with a verified training artifact are identified as
  artifact-backed in `docs/CONFIGS.md`. Other manuscript values remain
  reference values until their checkpoints and logs are released.

## Repository layout

```
MaskDINO/                 # standard Mask DINO decoder + our encoder
DI-MaskDINO/              # DI decoder + the same encoder
tools/
  prepare_datasets/       # PanNuke, CoNSeP, BUSI, Cellnuclei converters
  evaluation/             # COCO AP helpers and Dice/IoU metrics
  pannuke_pq/             # PanNuke mPQ / bPQ (optional analysis sweeps)
  repo_paths.py           # DATA_ROOT resolution
scripts/train/            # convenience launchers
scripts/evaluate/
tests/
docs/
data/                     # empty placeholder; do not commit images
```

Upstream Mask DINO and DI-MaskDINO packages are kept intact. Medical
registration now reads `DATA_ROOT` instead of a personal path.

## Configuration switches

| Switch | Config key | Off | On |
|---|---|---|---|
| Decoder | `MODEL.MaskDINO.TRANSFORMER_DECODER_NAME` | `MaskDINODecoder` (MaskDINO/) | `DIMaskDINODecoder` (DI-MaskDINO/) |
| Backbone | `MODEL.BACKBONE.NAME` | ResNet-50 / Swin-T baselines | `MambaVisionBackbone` |
| High-resolution routing | `MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES` | `["res3","res4","res5"]` | `["res2","res3","res4","res5"]` |
| Bidirectional SSM mixer | `MODEL.SEM_SEG_HEAD.USE_SSM_ENCODER` | `false` | `true` |

The intended four-level PanNuke Mask DINO ablation matrix is:

| Config | Routing | Mixer |
|---|---|---|
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_baseline.yaml` | off | off |
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_routed.yaml` | on | off |
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_mixer_only.yaml` | off | on |
| `MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml` | on | on |

The completed run that produced the reported SSM-MaskDINO fixed-split result
used five encoder levels (`res2` through `res6`) and a frozen ImageNet-1K
backbone. Its exact configuration is preserved separately as:

`MaskDINO/configs/medical/maskdino_mambavision_pannuke_reported.yaml`

Do not attribute the reported `35.24` box AP / `38.53` mask AP to the
four-level `...pannuke_ours.yaml`; no completed artifact verifies that mapping.

SSM-DI-MaskDINO:

`DI-MaskDINO/configs/medical/dimaskdino_mambavision_pannuke_ours_di.yaml`

Matching BUSI, Cellnuclei, and CoNSeP configs live next to these files.
See `docs/CONFIGS.md` for the mapping from paper tables to YAML files.

## Installation

The artifact-backed PanNuke run used Python 3.10.12, PyTorch 2.9.1+cu128,
torchvision 0.24.1+cu128, Detectron2 0.6, CUDA 12.8, and NumPy 2.2.6. Other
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
Backbone optimization behavior is configuration-specific; see
`docs/CONFIGS.md` rather than inferring it from `FREEZE_AT` alone.

```bash
export DATA_ROOT=/path/to/datasets
export PYTHONPATH="$PWD/MaskDINO:$PYTHONPATH"

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_pannuke_reported.yaml

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/consep/maskdino_mambavision_consep_ours.yaml

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_busi_ours.yaml

python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_cellnuclei_ours.yaml
```

DI decoder (same encoder):

```bash
export PYTHONPATH="$PWD/DI-MaskDINO:$PYTHONPATH"
python DI-MaskDINO/train_net.py --num-gpus 1 \
  --config-file DI-MaskDINO/configs/medical/dimaskdino_mambavision_pannuke_ours_di.yaml
```

`scripts/train/train.sh` wraps the same commands.

## Evaluation

COCO box AP and mask AP (Detectron2 `COCOEvaluator`). No 0.5 score cutoff;
top-K detections are used (`TEST.DETECTIONS_PER_IMAGE`).

```bash
python MaskDINO/train_net.py --num-gpus 1 \
  --config-file MaskDINO/configs/medical/maskdino_mambavision_pannuke_reported.yaml \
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
python tools/pannuke_pq/convert_preds.py \
  --preds coco_instances_results.json \
  --coco-gt $DATA_ROOT/pannuke/annotations/test.json \
  --out pred_masks.npy
python tools/pannuke_pq/evaluate_pq.py \
  --pred-masks pred_masks.npy \
  --true-dir gt_fold3 \
  --out-dir pq_metrics
```

Score-threshold, NMS, overlap, and minimum-area grids in
`tools/pannuke_pq/run_postprocess_sweep.py` are **optional diagnostic tools**.
Any value selected on test predictions is exploratory and must not be reported
as a held-out estimate.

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
