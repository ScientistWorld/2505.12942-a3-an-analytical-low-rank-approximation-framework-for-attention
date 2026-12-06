#!/bin/bash
# Baseline: SVD-LLM (activation-aware low-rank factorisation of every linear layer, one
# uniform ratio).  Compressor interface (data/task_io.py):  bash scripts/compressors/svd_llm.sh WORKDIR
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m baseline.svd_llm --workdir "$1"
