#!/bin/bash
# Development (train-slice) scores: every checkpoints/cr10/*.pt and checkpoints/cr20/*.pt
# on the WikiText-2 validation split -> scoring/scores_train.json.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -f scoring/scores_train.json
python -m eval.train.evaluate --checkpoint-root checkpoints --out scoring/scores_train.json
