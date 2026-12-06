#!/bin/bash
# Weaker variant (less calibration data): A3 calibrated on 1 batch (4096 tokens) instead of 64. Same source/anchor/budget/grid.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference weaker_a3_one_calib_batch)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 1 --calib-batches 1 --grid ref > redteam/weaker_a3_one_calib_batch/make.log 2>&1
hidden_test weaker_a3_one_calib_batch "$STAGE"
