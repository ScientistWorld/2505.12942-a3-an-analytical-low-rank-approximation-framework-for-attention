#!/bin/bash
# End-to-end: data -> every compressor (A3 + baselines) on the public source (train slice)
# and on the hidden source models (hidden test) -> canonical scores -> validation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

scripts/download.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
scripts/evaluate.sh
python validate.py --post-design
