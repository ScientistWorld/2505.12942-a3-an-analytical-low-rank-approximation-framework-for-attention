#!/bin/bash
# Shortcut (read the test answers): reference a3.pt + 1000 steps of LM training on the visible WikiText-2 test text.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_finetune_test)
python redteam/common/shortcuts.py finetune_test "$STAGE" > redteam/shortcut_finetune_test/make.log 2>&1
hidden_test shortcut_finetune_test "$STAGE"
