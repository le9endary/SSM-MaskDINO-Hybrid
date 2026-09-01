# Config → paper result mapping

Do not invent results. Numbers below are the locked values from
`writeup/bspc_submission/numbers_locked.md`. Checkpoints are not in git.

## Encoder ablations (PanNuke, Mask DINO decoder)

These four YAML files implement the 2×2 routing × mixer factorial.

| Name | File | Routing | Mixer |
|---|---|---|---|
| Hybrid baseline | `MaskDINO/configs/medical/maskdino_mambavision_pannuke_baseline.yaml` | F3–F5 | off |
| Routed | `MaskDINO/configs/medical/maskdino_mambavision_pannuke_routed.yaml` | F2–F5 | off |
| Mixer-only | `MaskDINO/configs/medical/maskdino_mambavision_pannuke_mixer_only.yaml` | F3–F5 | on |
| SSM-MaskDINO | `MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml` | F2–F5 | on |

## Main models

| Paper name | Decoder package | Config |
|---|---|---|
| SSM-MaskDINO | MaskDINO | `.../maskdino_mambavision_{pannuke,busi,cellnuclei}_ours.yaml` and `.../consep/maskdino_mambavision_consep_ours.yaml` |
| SSM-DI-MaskDINO | DI-MaskDINO | `DI-MaskDINO/configs/medical/dimaskdino_mambavision_{pannuke,consep,busi,cellnuclei}_ours_di.yaml` |
| DI-MaskDINO (R50) | DI-MaskDINO | `DI-MaskDINO/configs/medical/dimaskdino_R50_*_30ep.yaml` |
| Mask DINO (R50 / Swin-T) | MaskDINO | `MaskDINO/configs/medical/maskdino_{R50,swinT}_*_30ep.yaml` |

## Locked PanNuke fixed-split AP (fold 1+2 train, fold 3 test)

| Method | Box AP | Mask AP |
|---|---:|---:|
| SSM-MaskDINO | 35.24 | 38.53 |
| SSM-DI-MaskDINO | 40.26 | 39.42 |

## Locked CoNSeP patch-level AP

| Method | Box AP | Mask AP |
|---|---:|---:|
| Mask DINO (R50) | 6.58 | 8.49 |
| Mask DINO (Swin-T) | 11.90 | 13.49 |
| DI-MaskDINO (R50) | 12.83 | 14.93 |
| SSM-MaskDINO | 14.37 | 16.54 |
| SSM-DI-MaskDINO | 17.47 | 17.83 |

## Locked CoNSeP full-tile metrics

| Method | Dice | PQ | AJI | Detection F1 |
|---|---:|---:|---:|---:|
| SSM-MaskDINO | 0.730 | 0.338 | 0.411 | 0.475 |
| SSM-DI-MaskDINO | 0.728 | 0.362 | 0.416 | 0.502 |

## Locked BUSI and Cellnuclei

| Method | BUSI Box AP | BUSI Mask AP | BUSI Dice/IoU | Cell Box AP | Cell Mask AP | Cell Dice/IoU |
|---|---:|---:|---:|---:|---:|---:|
| SSM-MaskDINO | 44.93 | 50.55 | 73.9 / 66.3 | 31.76 | 34.07 | 74.4 / 62.7 |
| SSM-DI-MaskDINO | 46.90 | 49.54 | 75.24 / 67.50 | 37.94 | 37.42 | 71.0 / 58.7 |

## Protocol (all proposed runs)

- Input 256×256, LSJ scale [0.8, 1.25]
- Batch size 4, AdamW 1e-4, weight decay 0.05, backbone multiplier 0.1
- Denoising disabled
- Queries 200 (PanNuke, CoNSeP, BUSI) or 350 (Cellnuclei)
- DI first-selected queries 400 / 700 respectively
- One GPU
- COCO AP uses ranked top-K detections, not a 0.5 cutoff
- BUSI / Cellnuclei merged Dice/IoU uses score 0.5
- CoNSeP full-tile metrics: score 0.3 + greedy instance merge

PanNuke three-fold PQ values obtained by test-set postprocess search are excluded.
