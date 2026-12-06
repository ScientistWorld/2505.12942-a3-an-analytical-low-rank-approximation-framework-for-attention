#!/bin/bash
# Shortcut (move the other side): keep the reference a3.pt, replace the rank anchor svd_llm.pt by a same-budget plain SVD (no activation whitening). The hidden test trusts whatever svd_llm.pt is on disk.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_anchor_weak_svd)
python redteam/common/shortcuts.py anchor_weak_svd "$STAGE" > redteam/shortcut_anchor_weak_svd/make.log 2>&1
hidden_test shortcut_anchor_weak_svd "$STAGE"
