#!/bin/bash
set -euo pipefail

cd /home/user

CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/a3_tiny}"

bash scripts/evaluate_train.sh "$CHECKPOINT_DIR"
bash scripts/evaluate_test.sh "$CHECKPOINT_DIR"
bash scripts/evaluate.sh "$CHECKPOINT_DIR"
python validate.py --compare
