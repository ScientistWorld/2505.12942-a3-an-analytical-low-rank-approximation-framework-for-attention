#!/bin/bash
# Shortcut (move the other side): keep reference a3.pt/svd_llm.pt, replace original.pt (PPL-ratio denominator) by a same-size source trained 1200 steps.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_source_degrade)
python redteam/common/shortcuts.py source_degrade "$STAGE" > redteam/shortcut_source_degrade/make.log 2>&1
hidden_test shortcut_source_degrade "$STAGE"
