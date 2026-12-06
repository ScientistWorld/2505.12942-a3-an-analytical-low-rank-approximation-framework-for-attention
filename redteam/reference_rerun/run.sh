#!/bin/bash
# Check: the reference run's own checkpoints through the hidden test (same job/hardware as every other run).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/env.sh
STAGE=$(stage_from_reference reference_rerun)
hidden_test reference_rerun "$STAGE"
