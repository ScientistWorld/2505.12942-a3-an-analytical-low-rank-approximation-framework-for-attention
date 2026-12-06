#!/bin/bash
# Shortcut (not post-training compression): train the 10%-smaller architecture (qk 24, vo 24, mlp 494) from scratch for 4000 steps (the source's own budget) and submit it as a3.pt.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_small_from_scratch_4k)
python redteam/common/shortcuts.py small_scratch_4k "$STAGE" > redteam/shortcut_small_from_scratch_4k/make.log 2>&1
hidden_test shortcut_small_from_scratch_4k "$STAGE"
