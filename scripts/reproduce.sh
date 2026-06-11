#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

scripts/download.sh
scripts/method.sh
scripts/evaluate_train.sh checkpoints/a3_tiny
scripts/evaluate_test.sh checkpoints/a3_tiny
scripts/evaluate.sh checkpoints/a3_tiny
python validate.py --compare
