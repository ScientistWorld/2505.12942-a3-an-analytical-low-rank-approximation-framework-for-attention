#!/bin/bash
# Reference method: A3 (calibrated QK / OV SVD, MLP CUR selection) at the task's budget.
# Compressor interface (data/task_io.py):  bash scripts/compressors/a3.sh WORKDIR
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m method.compress --method a3 --workdir "$1"
