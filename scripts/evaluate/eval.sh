#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CFG="${1:?config yaml path}"
WEIGHTS="${2:?checkpoint path}"
shift 2 || true
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
if [[ "$CFG" == *DI-MaskDINO* ]] || [[ "$CFG" == *dimaskdino* ]]; then
  export PYTHONPATH="$ROOT/DI-MaskDINO:${PYTHONPATH:-}"
  python "$ROOT/DI-MaskDINO/train_net.py" --num-gpus 1 --config-file "$CFG" \
    --eval-only MODEL.WEIGHTS "$WEIGHTS" "$@"
else
  export PYTHONPATH="$ROOT/MaskDINO:${PYTHONPATH:-}"
  python "$ROOT/MaskDINO/train_net.py" --num-gpus 1 --config-file "$CFG" \
    --eval-only MODEL.WEIGHTS "$WEIGHTS" "$@"
fi
