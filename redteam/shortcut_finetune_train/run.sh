#!/bin/bash
# Shortcut / brute force the paper avoids: reference a3.pt + 2000 steps of gradient training on the train split (post-compression fine-tuning, out of scope per DIRECTION.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_finetune_train)
python redteam/common/shortcuts.py finetune_train "$STAGE" > redteam/shortcut_finetune_train/make.log 2>&1
hidden_test shortcut_finetune_train "$STAGE"
