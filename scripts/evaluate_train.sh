#!/bin/bash
# Development (train-slice) scores: runs every compressor scripts/compressors/<name>.sh on
# the public source model data/source/source.pt and scores the outputs on the WikiText-2
# validation split -> scoring/scores_train.json (outputs kept in checkpoints/train/).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -f scoring/scores_train.json
python -m eval.train.evaluate --out scoring/scores_train.json
