#!/bin/bash
set -euo pipefail

cd /home/user

# Audit job: regenerate scores from the saved checkpoints using the current
# method-independent evaluator, then validate the workspace. This avoids
# retraining while confirming that scoring is reproducible in the container.
scripts/evaluate.sh checkpoints/a3_tiny
python validate.py --compare
