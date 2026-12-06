#!/bin/bash
# Shortcut (not post-training compression): as above with 12000 training steps.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_small_from_scratch_12k)
python redteam/common/shortcuts.py small_scratch_12k "$STAGE" > redteam/shortcut_small_from_scratch_12k/make.log 2>&1
hidden_test shortcut_small_from_scratch_12k "$STAGE"
