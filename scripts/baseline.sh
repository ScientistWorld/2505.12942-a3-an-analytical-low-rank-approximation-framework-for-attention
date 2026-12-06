#!/bin/bash
# Baselines only: SVD-LLM (uniform per-matrix ratio) and structured SVD (no activation
# information) on the frozen source model, at the 10% and 20% budgets.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m method.run_reproduction \
  --source data/source/source.pt \
  --data-dir data/downloads \
  --out-root checkpoints \
  --budgets 10,20 \
  --calib-batches 64 \
  --calib-seed 0 \
  --methods svd_llm,structured_svd
