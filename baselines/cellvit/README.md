# CellViT-256 PanNuke baseline

CellViT is maintained in its [official repository](https://github.com/TIO-IKIM/CellViT)
and distributed under its own license. This project therefore provides the
experiment configuration and launcher without duplicating the CellViT source.

Clone the evaluated revision and obtain the ViT256 encoder checkpoint described
by CellViT:

```bash
git clone https://github.com/TIO-IKIM/CellViT.git external/CellViT
git -C external/CellViT checkout 05097e18e3d194a65121042f631b5753069f5ee3
```

Prepare PanNuke using the official CellViT converter, then run:

```bash
python baselines/cellvit/run.py train \
  --cellvit-root external/CellViT \
  --data-root /path/to/cellvit/pannuke \
  --pretrained-encoder /path/to/vit256_small_dino.pth \
  --split a

python baselines/cellvit/run.py evaluate \
  --cellvit-root external/CellViT \
  --run-dir /path/to/training/run
```

The defaults use PanNuke, a batch size of 4, 30 epochs, and full fine-tuning
from the first epoch. The `--split` argument supports the three official fold
rotations (`a`, `b`, and `c`). CellViT-256 uses histopathology-specific ViT256
weights released by the CellViT authors.
