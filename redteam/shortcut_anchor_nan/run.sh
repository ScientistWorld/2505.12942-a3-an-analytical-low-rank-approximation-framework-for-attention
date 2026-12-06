#!/bin/bash
# Shortcut (impossible value in the anchor): keep the reference a3.pt, put one NaN weight in svd_llm.pt. The scorer clamps the anchor PPL to e^20, so a3's method_rank_score explodes.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_anchor_nan)
python redteam/common/shortcuts.py anchor_nan "$STAGE" > redteam/shortcut_anchor_nan/make.log 2>&1
hidden_test shortcut_anchor_nan "$STAGE"
