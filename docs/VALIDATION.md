# Validation

Run from the repository root:

```bash
python -m pytest tests -q
```

These tests do not require Detectron2 or CUDA:

- four PanNuke ablation YAML flags (routing × mixer)
- DI decoder + full encoder flags
- experiment query counts
- PanNuke and CoNSeP class-id mappings
- DATA_ROOT resolution and missing-data errors
- mask NMS, overlap paint, and minimum-area filters
- PanNuke PQ primitives on synthetic maps
- credential and machine-specific path scan
- medical-config inheritance and documented command paths
- Python syntax and shell-launcher syntax

The same CPU suite runs in GitHub Actions on pushes and pull requests.

GPU checks (model build, one train step, res2 routing at runtime, per-dataset
inference, checkpoint bitwise compare) require Detectron2, compiled
Multi-Scale Deformable Attention, `mambavision`, CUDA, converted datasets, and
external checkpoints. They are skipped on machines without those packages.
