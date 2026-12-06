#!/bin/bash
# Check (calibration spread): reference source fixed; A3 re-run with calibration batches drawn with seed 1 (64 batches, same 6-point grid). Anchor and source unchanged.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference calibseed1)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 1 --grid ref --check-equiv > redteam/calibseed1/make.log 2>&1
hidden_test calibseed1 "$STAGE"
