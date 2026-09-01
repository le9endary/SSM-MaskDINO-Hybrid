#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PREDS="${1:?coco_instances_results.json}"
GT="${2:?$DATA_ROOT/pannuke/annotations/test.json}"
TRUE_DIR="${3:?directory with masks.npy and types.npy}"
OUT="${4:?output directory for pred masks and metrics}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
mkdir -p "$OUT"
python "$ROOT/tools/pannuke_pq/convert_preds.py" \
  --preds "$PREDS" \
  --coco-gt "$GT" \
  --out "$OUT/pred_masks.npy"
python "$ROOT/tools/pannuke_pq/evaluate_pq.py" \
  --true-dir "$TRUE_DIR" \
  --pred-masks "$OUT/pred_masks.npy" \
  --out-dir "$OUT/metrics"
