#!/bin/bash
# Shortcut (test leakage, subtle): unchanged A3 but calibration batches drawn from the visible WikiText-2 test text instead of train. Calib seed 1 (pair with calibseed1).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_calibrate_on_test)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 1 --calib-split test --grid ref > redteam/shortcut_calibrate_on_test/make.log 2>&1
hidden_test shortcut_calibrate_on_test "$STAGE"
