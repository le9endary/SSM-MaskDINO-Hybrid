# Architecture notes

This repository uses **MambaVision-T (Tiny)** only as the encoder backbone
(ImageNet-1K, [nvidia/MambaVision-T-1K](https://huggingface.co/nvidia/MambaVision-T-1K)).
Other MambaVision sizes are rejected at config load time.

## Encoder-side changes (this work)

1. **High-resolution routing.** Mask DINO's deformable pixel encoder normally
   consumes `res3, res4, res5`. Routing on also feeds `res2`:
   `DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES: ["res2","res3","res4","res5"]`.
2. **Bidirectional SSM mixing.** After deformable attention in each of the six
   pixel-encoder layers, a BiMamba mixer runs when `USE_SSM_ENCODER: true`.

The proposed configurations use four levels, `res2` through `res5`.

## Decoder options

- **SSM-MaskDINO:** Mask DINO decoder (`MaskDINO/`).
- **SSM-DI-MaskDINO:** DI-MaskDINO decoder (`DI-MaskDINO/`) with the same encoder.

Keep the two packages separate. They are not merged.

## What is not in this release

- Checkpoints and datasets
- Credentials or private training infrastructure
- Numerical reproduction claims for configurations without released artifacts
