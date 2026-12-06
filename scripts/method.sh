#!/bin/bash
# The reference method is the compressor scripts/compressors/a3.sh (A3; method/compress.py,
# method/a3.py).  The evaluators call every compressor on each source model at the 10% and
# 20% budgets.  This runs them on the public source and scores them on the validation split
# (outputs in checkpoints/train/<name>/cr{10,20}.pt, scores in scoring/scores_train.json).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

bash scripts/evaluate_train.sh
