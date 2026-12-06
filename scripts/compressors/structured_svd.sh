#!/bin/bash
# Baseline: the reference pipeline without activation information (plain SVD of the fused
# attention maps, weight-norm MLP channel selection).
# Compressor interface (data/task_io.py):  bash scripts/compressors/structured_svd.sh WORKDIR
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m method.compress --method structured_svd --workdir "$1"
