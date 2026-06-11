#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m eval.evaluate_lm \
  --checkpoint-dir "${1:-checkpoints/a3_tiny}" \
  --data-dir data/downloads \
  --out scoring/scores.json \
  --experiment-name "${A3_EXPERIMENT:-local_wikitext2_mixed_15pct_pretraining}" \
  --seq-len "${A3_SEQ_LEN:-128}" \
  --batch-size "${A3_BATCH_SIZE:-32}" \
  --batches "${A3_EVAL_BATCHES:-80}"
