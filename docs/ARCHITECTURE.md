# Architecture notes

This repository does not propose a new backbone. **MambaVision-T** (ImageNet-1K)
is used as a public hybrid encoder.

## Encoder-side changes (this work)

1. **High-resolution routing.** Mask DINO's deformable pixel encoder normally
   consumes `res3, res4, res5`. Routing on also feeds `res2`:
   `DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES: ["res2","res3","res4","res5"]`.
2. **Bidirectional SSM mixing.** After deformable attention in each of the six
   pixel-encoder layers, a BiMamba mixer runs when `USE_SSM_ENCODER: true`.

The mask head still uses the multi-scale features from the pixel decoder
(`IN_FEATURES: ["res2","res3","res4","res5"]`) in the reported configs.

## Decoder options

- **SSM-MaskDINO:** Mask DINO decoder (`MaskDINO/`).
- **SSM-DI-MaskDINO:** DI-MaskDINO decoder (`DI-MaskDINO/`), same encoder.

Keep the two packages separate. They are not merged.

## What is not in this release

- `arch_v2` / `arch_v3` / `res6` experimental encoder variants
- Test-tuned PanNuke three-fold PQ numbers
- Checkpoints, datasets, Modal credentials
