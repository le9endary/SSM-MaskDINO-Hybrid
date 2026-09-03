# SSM-MaskDINO

Joint medical object detection and instance segmentation with state-space enhanced Mask DINO.

---

## Overview

Reliable instance segmentation in medical imaging supports quantitative analysis that clinicians and researchers depend on: counting and classifying nuclei in histopathology, delineating lesions in ultrasound, and separating individual cells in fluorescence microscopy. Many downstream tasks require not only pixel-level masks but also **where each object is** (bounding box) and **what it is** (class label). A single model that predicts class, box, and mask together avoids separate pipelines for detection and segmentation.

**SSM-MaskDINO** and **SSM-DI-MaskDINO** extend [Mask DINO](https://github.com/IDEA-Research/MaskDINO) and [DI-MaskDINO](https://github.com/IDEA-Research/DI-MaskDINO) for this joint prediction task on medical images. We keep the standard query-based decoder (class + box + mask from each query) and improve the **pixel encoder** that feeds it:

1. **MambaVision-T backbone** — hierarchical features combining local convolution, state-space sequence modeling, and self-attention.
2. **High-resolution routing** — the finest feature map (`res2`) enters the deformable multi-scale encoder, so boundary and texture cues interact with semantic features before query decoding.
3. **Bidirectional SSM mixing (BiMamba)** — after each deformable attention layer, information propagates across the full token sequence in both directions, extending context beyond sparse sampling locations.

The same encoder is paired with either the Mask DINO decoder (**SSM-MaskDINO**) or the DI-MaskDINO decoder (**SSM-DI-MaskDINO**). We evaluate on four public benchmarks covering histopathology, breast ultrasound, and fluorescence microscopy.

---

## Medical datasets

| Dataset | Modality | Task | Classes | Train / Test |
|---|---|---|---|---|
| [PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) | Histopathology (H&E) | Nucleus instance seg. | 5 nuclear types | folds 1+2 / fold 3 (~5,179 / 2,722 patches) |
| [CoNSeP](https://warwick.ac.uk/fac/cross_fac/tia/data/hovernet/) | Histopathology (H&E) | Nucleus instance seg. | 4 merged types | 649 / 322 patches (256×256); 27 / 14 full tiles |
| [BUSI](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) | Breast ultrasound | Lesion instance seg. | 1 (lesion) | 452+64 val / 131 |
| [Cellnuclei](https://github.com/JunMa11/MedSegBench) | Fluorescence microscopy | Nucleus instance seg. | 1 (nucleus) | 469+67 val / 134 |

All experiments use **256×256** input, AdamW (lr 1e-4), batch size 4, and 30 epochs unless noted. Denoising is disabled to match the medical protocol in our study.

---

## Results

Reported numbers from our manuscript evaluation protocol. Train each model locally to reproduce; configs match the paper settings in [`docs/CONFIGS.md`](docs/CONFIGS.md).

### PanNuke (fold 3 test, COCO AP)

| Method | Box AP | Mask AP |
|---|---:|---:|
| SSM-MaskDINO | **35.24** | **38.53** |
| SSM-DI-MaskDINO | **40.26** | **39.42** |

Encoder ablations on PanNuke (Mask DINO decoder, shared backbone):

| Configuration | Routing | BiMamba | Mask AP |
|---|---|---|---|
| Baseline | F3–F5 | off | 37.09 |
| Routed only | F2–F5 | off | 37.91 |
| Mixer only | F3–F5 | on | 37.64 |
| **SSM-MaskDINO (full)** | **F2–F5** | **on** | **38.53** |

### CoNSeP

**Patch-level COCO AP (256×256 training patches):**

| Method | Box AP | Mask AP |
|---|---:|---:|
| Mask DINO (R50) | 6.58 | 8.49 |
| Mask DINO (Swin-T) | 11.90 | 13.49 |
| DI-MaskDINO (R50) | 12.83 | 14.93 |
| **SSM-MaskDINO** | **14.37** | **16.54** |
| **SSM-DI-MaskDINO** | **17.47** | **17.83** |

**Full-tile metrics (1000×1000, official 14 test tiles):**

| Method | Dice | PQ | AJI | Det. F1 |
|---|---:|---:|---:|---:|
| **SSM-MaskDINO** | **0.730** | 0.338 | 0.411 | 0.475 |
| **SSM-DI-MaskDINO** | 0.728 | **0.362** | **0.416** | **0.502** |

### BUSI and Cellnuclei

| Method | BUSI Box AP | BUSI Mask AP | BUSI Dice / IoU | Cell. Box AP | Cell. Mask AP | Cell. Dice / IoU |
|---|---:|---:|---:|---:|---:|---:|
| **SSM-MaskDINO** | 44.93 | **50.55** | **73.9 / 66.3** | 31.76 | 34.07 | **74.4 / 62.7** |
| **SSM-DI-MaskDINO** | **46.90** | 49.54 | 75.2 / 67.5 | **37.94** | **37.42** | 71.0 / 58.7 |

---

## Installation

Tested with Python 3.10.12, PyTorch 2.9.1 (CUDA 12.8), torchvision 0.24.1, Detectron2 0.6, and NumPy 2.2.6.

```bash
conda create -n ssm-maskdino python=3.10 -y
conda activate ssm-maskdino

# Install PyTorch for your CUDA toolkit: https://pytorch.org
pip install -U opencv-python
pip install git+https://github.com/facebookresearch/detectron2.git
pip install git+https://github.com/cocodataset/panopticapi.git
pip install -r requirements.txt
pip install mambavision huggingface_hub medsegbench

# Compile multi-scale deformable attention (set CUDA_HOME to your CUDA toolkit)
cd MaskDINO/maskdino/modeling/pixel_decoder/ops && sh make.sh
cd ../../../../../DI-MaskDINO/dimaskdino/modeling/pixel_decoder/ops && sh make.sh
cd ../../../../../
```

MambaVision-T (Tiny) ImageNet-1K weights from [nvidia/MambaVision-T-1K](https://huggingface.co/nvidia/MambaVision-T-1K) download automatically on the first training run.

Set the dataset root (defaults to `./data` if unset):

```bash
export DATA_ROOT=/path/to/datasets
mkdir -p "$DATA_ROOT"
```

---

## Quick start

After preparing a dataset (see sections below):

```bash
# Train SSM-MaskDINO on PanNuke
python run.py train --dataset pannuke

# Train SSM-DI-MaskDINO
python run.py train --dataset pannuke --decoder di-maskdino

# Evaluate a trained checkpoint
python run.py evaluate --dataset pannuke \
  --weights output/ssm_maskdino_pannuke/model_final.pth
```

Checkpoints and logs are saved under `output/` (e.g. `output/ssm_maskdino_pannuke/model_final.pth`).

---

## Procedure

The workflow for each dataset follows the same stages:

1. **Download** the raw public release.
2. **Convert** to COCO instance format with the provided scripts.
3. **Train** with `run.py` (config is selected automatically from `--dataset` and `--decoder`).
4. **Evaluate** with COCO box/mask AP and any dataset-specific metrics.

### Models available via `run.py`

| Command | Model | Config |
|---|---|---|
| `python run.py train --dataset {name}` | SSM-MaskDINO | `ssm_maskdino_{name}.yaml` |
| `python run.py train --dataset {name} --decoder di-maskdino` | SSM-DI-MaskDINO | `ssm_di_maskdino_{name}.yaml` |
| `python run.py train --dataset {name} --backbone r50` | Mask DINO (ResNet-50) | `maskdino_R50_{name}_30ep.yaml` |
| `python run.py train --dataset {name} --backbone swin` | Mask DINO (Swin-T) | `maskdino_swinT_{name}_30ep.yaml` |

Supported `{name}` values: `pannuke`, `consep`, `busi`, `cellnuclei`.

### Encoder ablations (PanNuke)

```bash
python run.py train --dataset pannuke --no-routing --no-ssm-mixer   # baseline: F3–F5, mixer off
python run.py train --dataset pannuke --routing --no-ssm-mixer      # routing only
python run.py train --dataset pannuke --no-routing --ssm-mixer    # mixer only
python run.py train --dataset pannuke                             # full SSM-MaskDINO
```

### CLI reference

| Argument | Default | Description |
|---|---|---|
| `--decoder` | `maskdino` | `maskdino` or `di-maskdino` |
| `--backbone` | `mambavision` | `mambavision` = **MambaVision-T** encoder; `r50` / `swin` = Mask DINO baselines |
| `--routing` | from YAML | `--routing` / `--no-routing` for F2 inclusion |
| `--ssm-mixer` | from YAML | `--ssm-mixer` / `--no-ssm-mixer` for BiMamba |
| `--output-dir` | from YAML | override checkpoint directory |
| `--opts` | — | extra Detectron2 overrides, e.g. `SOLVER.IMS_PER_BATCH 2` |
| `--dry-run` | — | print the resolved training command without running |

---

## Dataset preparation and experiments

### PanNuke

**Overview.** PanNuke contains 256×256 H&E patches with instance labels for five nuclear types (Neoplastic, Inflammatory, Connective, Dead, Epithelial). We train on folds 1 and 2 and evaluate on fold 3, following the standard fixed split used in nucleus segmentation benchmarks.

**Download** from Hugging Face ([RationAI/PanNuke](https://huggingface.co/datasets/RationAI/PanNuke)):

```bash
SNAP="$DATA_ROOT/pannuke_raw/datasets--RationAI--PanNuke/snapshots/main"
mkdir -p "$SNAP/data"
huggingface-cli download RationAI/PanNuke --repo-type dataset \
  --local-dir "$SNAP/data"
```

**Convert** to COCO:

```bash
python tools/prepare_datasets/convert_pannuke_hf.py
```

Output layout:

```text
$DATA_ROOT/pannuke/
  annotations/train.json    # ~5,179 images
  annotations/test.json     # 2,722 images
  images/train/
  images/test/
```

**Train and evaluate:**

```bash
python run.py train --dataset pannuke
python run.py evaluate --dataset pannuke \
  --weights output/ssm_maskdino_pannuke/model_final.pth
```

**PanNuke mPQ / bPQ** (optional, after evaluation produces `coco_instances_results.json`):

```bash
python tools/pannuke_pq/export_gt_fold3.py \
  --coco-json "$DATA_ROOT/pannuke/annotations/test.json" --out-dir gt_fold3
python tools/pannuke_pq/convert_preds.py \
  --preds output/ssm_maskdino_pannuke/coco_instances_results.json \
  --coco-gt "$DATA_ROOT/pannuke/annotations/test.json" --out pred_masks.npy
python tools/pannuke_pq/evaluate_pq.py \
  --pred-masks pred_masks.npy --true-dir gt_fold3 --out-dir pq_metrics
```

**Optional:** Warwick 3-fold layout for cross-validation — `python tools/prepare_datasets/convert_pannuke_3fold_warwick.py`

---

### CoNSeP

**Overview.** CoNSeP provides 1000×1000 H&E tiles with nucleus instance annotations. We extract 256×256 overlapping patches for training (649 train / 322 test patches) and report both patch-level COCO AP and full-tile metrics (Dice, PQ, AJI, detection F1) on the official 14 test tiles.

**Download** the [HoVer-Net CoNSeP release](https://warwick.ac.uk/fac/cross_fac/tia/data/hovernet/) and extract to:

```text
$DATA_ROOT/consep_raw/official/CoNSeP/
  Train/Images/   Train/Labels/
  Test/Images/    Test/Labels/
```

**Convert** full tiles and training patches:

```bash
python tools/prepare_datasets/convert_consep_official.py \
  --raw-root "$DATA_ROOT/consep_raw/official/CoNSeP"

python tools/prepare_datasets/convert_consep_patches.py \
  --raw-root "$DATA_ROOT/consep_raw/official/CoNSeP"

python tools/prepare_datasets/validate_consep.py   # writes overlay checks to consep/meta/validation_viz/
```

**Train and evaluate (patch-level AP):**

```bash
python run.py train --dataset consep
python run.py evaluate --dataset consep \
  --weights output/ssm_maskdino_consep/model_final.pth
```

**Full-tile evaluation** (Dice, PQ, AJI, detection F1):

```bash
python MaskDINO/tools/run_official_consep_eval.py \
  --config MaskDINO/configs/medical/consep/ssm_maskdino_consep.yaml \
  --weights output/ssm_maskdino_consep/model_final.pth \
  --raw-root "$DATA_ROOT/consep_raw/official/CoNSeP" \
  --output-dir output/consep_fulltile_eval
```

Add `--framework dimaskdino` with the DI config for SSM-DI-MaskDINO.

---

### BUSI

**Overview.** BUSI (BusiMSBench, 256 px) contains breast ultrasound images with binary lesion masks. Each lesion is treated as one instance. Merged-mask Dice and IoU are reported at score threshold 0.5.

**Download** via MedSegBench:

```bash
pip install medsegbench
python -c "from medsegbench import BusiMSBench; BusiMSBench('train', size=256, download=True)"
```

**Convert:**

```bash
python tools/prepare_datasets/convert_busi_medsegbench.py
```

**Train, evaluate, and compute Dice/IoU:**

```bash
python run.py train --dataset busi
python run.py evaluate --dataset busi \
  --weights output/ssm_maskdino_busi/model_final.pth

python tools/evaluation/eval_medical_instance_metrics.py \
  --gt "$DATA_ROOT/busi/annotations/test.json" \
  --pred output/ssm_maskdino_busi/coco_instances_results.json \
  --dataset busi --score-thresh 0.5 --out output/busi_metrics.json
```

---

### Cellnuclei

**Overview.** CellnucleiMSBench provides 256×256 fluorescence microscopy images. Each connected foreground component is one nucleus instance. The model uses 350 object queries (700 first-selected for DI-MaskDINO).

**Download:**

```bash
pip install medsegbench
python -c "from medsegbench import CellnucleiMSBench; CellnucleiMSBench('train', size=256, download=True)"
```

**Convert:**

```bash
python tools/prepare_datasets/convert_cellnuclei_medsegbench.py
```

**Train, evaluate, and compute Dice/IoU:**

```bash
python run.py train --dataset cellnuclei
python run.py evaluate --dataset cellnuclei \
  --weights output/ssm_maskdino_cellnuclei/model_final.pth

python tools/evaluation/eval_medical_instance_metrics.py \
  --gt "$DATA_ROOT/cellnuclei/annotations/test.json" \
  --pred output/ssm_maskdino_cellnuclei/coco_instances_results.json \
  --dataset cellnuclei --score-thresh 0.5 --out output/cellnuclei_metrics.json
```

**Qualitative comparison panels:**

```bash
python MaskDINO/visualize_medical_inst.py --dataset cellnuclei --mode compare \
  --config MaskDINO/configs/medical/ssm_maskdino_cellnuclei.yaml \
  --weights output/ssm_maskdino_cellnuclei/model_final.pth \
  --num-images 12
```

---

## MambaVision backbone (T only)

SSM-MaskDINO uses the public [MambaVision](https://github.com/NVlabs/MambaVision) package as its encoder. **Only MambaVision-T (Tiny) is supported** in this release:

| Item | Value |
|---|---|
| Variant | **T** (Tiny) — aliases `T`, `TINY` in config |
| Pretrained weights | [nvidia/MambaVision-T-1K](https://huggingface.co/nvidia/MambaVision-T-1K) |
| Feature channels | res2=80, res3=160, res4=320, res5=640 |
| CLI flag | `--backbone mambavision` |

MambaVision-S, B, and L are **not** supported: they use different channel widths and would require retuning the pixel encoder and published configs. If you set another variant in YAML, training stops with a clear error:

```yaml
MODEL:
  BACKBONE:
    NAME: "build_mambavision_backbone"
    MAMBAVISION_VARIANT: "T"   # must stay T
```

To swap the backbone entirely, use the Mask DINO baselines instead:

```bash
python run.py train --dataset pannuke --backbone r50
python run.py train --dataset pannuke --backbone swin
```

---

## Architecture

```
Input image (256×256)
    │
    ▼
MambaVision-T backbone  →  res2, res3, res4, res5
    │
    ▼
Deformable pixel encoder  (res2–res5 routed; 6 layers)
    │  each layer: MSDeformAttn  →  BiMamba mixer
    ▼
Query decoder  (Mask DINO  or  DI-MaskDINO)
    │
    ▼
Per-query outputs:  class  +  bounding box  +  instance mask
```

Encoder details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Config-to-result mapping: [`docs/CONFIGS.md`](docs/CONFIGS.md).

---

## CellViT comparison (PanNuke)

We compare against an independently reproduced CellViT-256 baseline under the matched three-fold PanNuke protocol. Setup and commands are in [`baselines/cellvit/README.md`](baselines/cellvit/README.md).

---

## Repository layout

```text
MaskDINO/                 Mask DINO decoder + medical pixel encoder
DI-MaskDINO/              DI-MaskDINO decoder + same encoder
run.py                    unified train / evaluate interface
tools/prepare_datasets/   COCO conversion scripts
tools/evaluation/         merged-mask Dice/IoU metrics
tools/pannuke_pq/         PanNuke mPQ and bPQ
baselines/cellvit/        CellViT-256 PanNuke comparison
configs/                  see MaskDINO/configs/medical/ and DI-MaskDINO/configs/medical/
tests/                    config, metric, and release checks
data/                     converted datasets (see data/README.md)
```

---

## Tests

```bash
python -m pytest tests -q
```

---

## License and citation

Released under the Apache License 2.0. See `LICENSE`, `NOTICE`, and `CITATION.cff`.

Please cite this work and the upstream projects when you use them: Mask DINO, DI-MaskDINO, Detectron2, MambaVision, and the respective dataset publications.
