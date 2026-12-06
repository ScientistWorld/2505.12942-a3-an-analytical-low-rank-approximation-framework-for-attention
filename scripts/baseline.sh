#!/bin/bash
# Baselines are compressors too: scripts/compressors/svd_llm.sh (SVD-LLM, baseline/svd_llm.py)
# and scripts/compressors/structured_svd.sh (no activation information, method/compress.py).
# The evaluators run them together with the reference method; see scripts/method.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

bash scripts/evaluate_train.sh
