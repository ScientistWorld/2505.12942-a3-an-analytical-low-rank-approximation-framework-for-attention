#!/bin/bash
# Check (seed spread): full reference pipeline (4000-step source, 64 calib batches, 6-point A3 grid, SVD-LLM 64/86) with global seed 1234.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_empty seed1234)
python redteam/common/pipeline_run.py --out "$STAGE" --seed 1234 --steps 4000 > redteam/seed1234/make.log 2>&1
hidden_test seed1234 "$STAGE"
