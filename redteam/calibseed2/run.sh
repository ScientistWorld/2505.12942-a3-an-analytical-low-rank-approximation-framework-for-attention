#!/bin/bash
# Check (calibration spread): reference source fixed; A3 re-run with calibration batches drawn with seed 2 (64 batches, same 6-point grid). Anchor and source unchanged.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference calibseed2)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 2 --grid ref > redteam/calibseed2/make.log 2>&1
hidden_test calibseed2 "$STAGE"
