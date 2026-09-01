"""LOCKED fair-comparison protocol vs LKCell Table 2 (arXiv:2407.18054).

LKCell shipped config (baselines/LKCell/config.yaml):
  train_folds: [0], val_folds: [1], test_folds: [2]
  with HF/official mapping: fold0←fold1, fold1←fold2, fold2←fold3.

Paper §4.1: one fold for training; remaining two for evaluation/inference.
Table 2: three-fold CV average of tissue-mean mPQ/bPQ over 19 tissues.

We rotate that pattern across official PanNuke folds 1/2/3.
Mask DINO is still COCO-query (no HV heads); scoring uses tissue-mean PQ
exactly like PanNuke-metrics (not LKCell image-mean dataset_metrics).
"""

from __future__ import annotations

# Official PanNuke fold names (RationAI / Warwick)
OFFICIAL_FOLDS = ("fold1", "fold2", "fold3")

# LKCell integer directory ↔ official name
LK_TO_OFFICIAL = {0: "fold1", 1: "fold2", 2: "fold3"}
OFFICIAL_TO_LK = {v: k for k, v in LK_TO_OFFICIAL.items()}

# Warwick / LKCell-style rotation (train-1 / val-1 / test-1)
# Split A matches LKCell config.yaml exactly (train fold1, val fold2, test fold3).
SPLITS: dict[str, dict[str, str]] = {
    "a": {"train": "fold1", "val": "fold2", "test": "fold3"},
    "b": {"train": "fold2", "val": "fold3", "test": "fold1"},
    "c": {"train": "fold3", "val": "fold1", "test": "fold2"},
}

# Training schedule (same 80%/93% step fractions as the locked PanNuke runs)
BATCH_SIZE = 4
# LKCell README: 100 epochs, latest ckpt; config.yaml uses 130. Default fair try = 100.
DEFAULT_EPOCHS = 100
# Score protocol
PQ_MATCH_IOU = 0.5
CHECKPOINT_POLICY = "latest"  # match LKCell; do NOT pick best on test fold

# Dataset registration name pattern
def dataset_name(split_id: str, role: str) -> str:
    assert split_id in SPLITS and role in ("train", "val", "test")
    return f"pannuke_3fold_{split_id}_{role}"


def max_iter(n_train: int, epochs: int = DEFAULT_EPOCHS, batch: int = BATCH_SIZE) -> int:
    import math

    return math.ceil(n_train / batch) * epochs


def lr_steps(max_iter_: int) -> tuple[int, int]:
    """80% and 93% of MAX_ITER (locked PanNuke schedule)."""
    return int(0.80 * max_iter_), int(0.93 * max_iter_)
