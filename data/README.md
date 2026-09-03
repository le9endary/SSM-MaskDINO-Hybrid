# Datasets

Converted datasets live under `DATA_ROOT` (default: `<repo>/data/`). Raw files
and checkpoints are excluded from version control.

## Directory layout

After conversion, `DATA_ROOT` should contain:

```text
pannuke/
  annotations/train.json
  annotations/test.json
  images/train/
  images/test/

pannuke_3fold/          # optional — Warwick 3-fold cross-validation layout
consep/                 # full 1000×1000 tiles (27 train / 14 test)
consep_patches/         # 256² patches used for training (649 train / 322 test)
consep_raw/official/CoNSeP/   # raw HoVer-Net release (Train/ and Test/)
busi/
cellnuclei/
```

Dataset registration is automatic when the annotation files exist. See the root
[`README.md`](../README.md) for download and conversion commands for each dataset.
