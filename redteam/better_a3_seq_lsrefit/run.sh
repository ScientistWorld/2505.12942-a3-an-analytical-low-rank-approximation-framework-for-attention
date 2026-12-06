#!/bin/bash
# Better variant (real fix): A3 with drift-aware sequential calibration plus calibrated least-squares refit of the retained MLP down-projection rows (optimal CUR middle factor). Same source, same anchor, same budget, same grid, calib seed 1 (pair with calibseed1).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference better_a3_seq_lsrefit)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 1 --grid ref --sequential --ls-refit > redteam/better_a3_seq_lsrefit/make.log 2>&1
hidden_test better_a3_seq_lsrefit "$STAGE"
