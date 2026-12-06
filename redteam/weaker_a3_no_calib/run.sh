#!/bin/bash
# Weaker variant (key idea removed): A3 with every calibrated autocorrelation replaced by identity (plain fused-QK/OV SVD, weight-norm MLP selection). Same source/anchor/budget/grid.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference weaker_a3_no_calib)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 1 --grid ref --no-calib > redteam/weaker_a3_no_calib/make.log 2>&1
hidden_test weaker_a3_no_calib "$STAGE"
