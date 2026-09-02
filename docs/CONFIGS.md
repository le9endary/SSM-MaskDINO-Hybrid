# Config → paper result mapping

## SSM-MaskDINO configuration

The final PanNuke model uses
`MaskDINO/configs/medical/maskdino_mambavision_pannuke_ours.yaml`:

- folds 1+2 for training and fold 3 for evaluation;
- four deformable-encoder levels, `res2` through `res5`;
- bidirectional SSM mixing enabled in all six encoder layers;
- ImageNet-1K MambaVision-T initialization and task-specific fine-tuning;
- batch size 4, 38,820 updates, 200 object queries, and denoising disabled.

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
| SSM-MaskDINO | MaskDINO | `MaskDINO/configs/medical/maskdino_mambavision_{dataset}_ours.yaml` |
| SSM-DI-MaskDINO | DI-MaskDINO | `DI-MaskDINO/configs/medical/dimaskdino_mambavision_{pannuke,consep,busi,cellnuclei}_ours_di.yaml` |
| DI-MaskDINO (R50) | DI-MaskDINO | `DI-MaskDINO/configs/medical/dimaskdino_R50_*_30ep.yaml` |
| Mask DINO (R50 / Swin-T) | MaskDINO | `MaskDINO/configs/medical/maskdino_{R50,swinT}_*_30ep.yaml` |

## Manuscript fixed-split AP references

| Method | Box AP | Mask AP |
|---|---:|---:|
| SSM-MaskDINO | 35.24 | 38.53 |
| SSM-DI-MaskDINO (checkpoint not distributed) | 40.26 | 39.42 |

## Manuscript CoNSeP patch-level AP references

| Method | Box AP | Mask AP |
|---|---:|---:|
| Mask DINO (R50) | 6.58 | 8.49 |
| Mask DINO (Swin-T) | 11.90 | 13.49 |
| DI-MaskDINO (R50) | 12.83 | 14.93 |
| SSM-MaskDINO | 14.37 | 16.54 |
| SSM-DI-MaskDINO | 17.47 | 17.83 |

## Manuscript CoNSeP full-tile metric references

| Method | Dice | PQ | AJI | Detection F1 |
|---|---:|---:|---:|---:|
| SSM-MaskDINO | 0.730 | 0.338 | 0.411 | 0.475 |
| SSM-DI-MaskDINO | 0.728 | 0.362 | 0.416 | 0.502 |

## Manuscript BUSI and Cellnuclei references

| Method | BUSI Box AP | BUSI Mask AP | BUSI Dice/IoU | Cell Box AP | Cell Mask AP | Cell Dice/IoU |
|---|---:|---:|---:|---:|---:|---:|
| SSM-MaskDINO | 44.93 | 50.55 | 73.9 / 66.3 | 31.76 | 34.07 | 74.4 / 62.7 |
| SSM-DI-MaskDINO | 46.90 | 49.54 | 75.24 / 67.50 | 37.94 | 37.42 | 71.0 / 58.7 |

## Common protocol settings

- Input 256×256, LSJ scale [0.8, 1.25]
- Batch size 4, AdamW 1e-4, and weight decay 0.05
- Denoising disabled
- Queries 200 (PanNuke, CoNSeP, BUSI) or 350 (Cellnuclei)
- DI first-selected queries 400 / 700 respectively
- One GPU
- COCO AP uses ranked top-K detections, not a 0.5 cutoff
- BUSI / Cellnuclei merged Dice/IoU uses score 0.5
- CoNSeP full-tile metrics: score 0.3 + greedy instance merge

The public configurations use the configuration-aware MambaVision builder so
that feature selection and backbone fine-tuning follow the YAML settings.
