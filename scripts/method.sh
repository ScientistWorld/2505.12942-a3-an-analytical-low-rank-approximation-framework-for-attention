#!/bin/bash
# Reference reproduction: A3 (+ the SVD-LLM and structured-SVD baselines) applied to the
# frozen source model data/source/source.pt at the 10% and 20% parameter budgets.
# Writes checkpoints/cr10/{a3,svd_llm,structured_svd}.pt and checkpoints/cr20/....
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
  --methods a3,svd_llm,structured_svd
