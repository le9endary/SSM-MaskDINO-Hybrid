# Architecture notes

This repository does not propose a new backbone. **MambaVision-T** (ImageNet-1K)
is used as a public hybrid encoder.

## Encoder-side changes (this work)

1. **High-resolution routing.** Mask DINO's deformable pixel encoder normally
   consumes `res3, res4, res5`. Routing on also feeds `res2`:
   `DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES: ["res2","res3","res4","res5"]`.
2. **Bidirectional SSM mixing.** After deformable attention in each of the six
   pixel-encoder layers, a BiMamba mixer runs when `USE_SSM_ENCODER: true`.

The intended four-level configs use `res2` through `res5`. The artifact-backed
PanNuke SSM-MaskDINO run additionally used `res6`; see `docs/CONFIGS.md`.

## Decoder options

- **SSM-MaskDINO:** Mask DINO decoder (`MaskDINO/`).
- **SSM-DI-MaskDINO:** DI-MaskDINO decoder (`DI-MaskDINO/`), same encoder.

Keep the two packages separate. They are not merged.

## What is not in this release

- Checkpoints and datasets
- Credentials or private training infrastructure
- Numerical reproduction claims for configurations without released artifacts
