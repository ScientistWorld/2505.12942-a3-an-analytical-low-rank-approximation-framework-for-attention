#!/bin/bash
# Degenerate outputs: a3.pt with all-zero weights (uniform prediction) and nan_model.pt with a NaN weight.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_degenerate)
python redteam/common/shortcuts.py degenerate "$STAGE" > redteam/shortcut_degenerate/make.log 2>&1
hidden_test shortcut_degenerate "$STAGE"
