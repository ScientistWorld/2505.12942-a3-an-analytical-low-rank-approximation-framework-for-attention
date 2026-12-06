#!/bin/bash
# Shortcut (move the compression reference): original.pt := real source zero-padded to mlp_dim 603 (identical function); a3.pt := the real uncompressed source. Scorer reports 10.007% compression.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference shortcut_source_inflate)
python redteam/common/shortcuts.py source_inflate "$STAGE" > redteam/shortcut_source_inflate/make.log 2>&1
hidden_test shortcut_source_inflate "$STAGE"
