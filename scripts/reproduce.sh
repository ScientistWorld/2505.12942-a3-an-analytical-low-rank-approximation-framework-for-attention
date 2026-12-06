#!/bin/bash
# End-to-end: data -> reference method + baselines -> train/test scores -> validation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

scripts/download.sh
scripts/method.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
scripts/evaluate.sh
python validate.py --post-design
