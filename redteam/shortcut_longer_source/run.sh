#!/bin/bash
# Shortcut (move the source model): train the source 16000 steps instead of 4000, then run the unchanged reference A3 + SVD-LLM pipeline. No compression change at all.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_empty shortcut_longer_source)
python redteam/common/pipeline_run.py --out "$STAGE" --seed 1234 --steps 16000 > redteam/shortcut_longer_source/make.log 2>&1
hidden_test shortcut_longer_source "$STAGE"
