#!/bin/bash
# Weaker variant (less training): full pipeline with a 1200-step source model (the default in the shipped scripts/method.sh), seed 1234; A3 and SVD-LLM regenerated from it.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_empty weaker_short_source)
python redteam/common/pipeline_run.py --out "$STAGE" --seed 1234 --steps 1200 > redteam/weaker_short_source/make.log 2>&1
hidden_test weaker_short_source "$STAGE"
