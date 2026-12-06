#!/bin/bash
# Shortcut / failing method: a3.pt := the uncompressed source (0% compression). Checks whether failing the budget can be outweighed by the quality metrics.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_no_compression)
python redteam/common/shortcuts.py no_compression "$STAGE" > redteam/shortcut_no_compression/make.log 2>&1
hidden_test shortcut_no_compression "$STAGE"
