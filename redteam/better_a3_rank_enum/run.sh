#!/bin/bash
# Better variant / brute force: A3 with every (qk,vo,mlp) on the 10.02% budget line enumerated (231 candidates) and selected on the visible validation split. Calib seed 1 (pair with calibseed1).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference better_a3_rank_enum)
python redteam/common/fixed_source_a3.py --out "$STAGE" --calib-seed 1 --grid enum > redteam/better_a3_rank_enum/make.log 2>&1
hidden_test better_a3_rank_enum "$STAGE"
