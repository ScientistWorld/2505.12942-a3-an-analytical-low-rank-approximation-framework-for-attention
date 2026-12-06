#!/bin/bash
# Final hardening job: rerun the reference end to end from the final code (A3 rank
# selection now enumerates every equal-budget (qk, vo, mlp)), score train/test,
# validate, then rerun the variants and shortcuts through the hidden test.
set -uo pipefail
cd /home/user
LOG=redteam/hardened
mkdir -p "$LOG"
if [ -d checkpoints/_hardened_ref/data_source ]; then
  cp -a checkpoints/_hardened_ref/data_source/. data/source/
  cp -a checkpoints/_hardened_ref/data_code/tiny_transformer.py data/tiny_transformer.py
fi
nvidia-smi > "$LOG/nvidia_smi.txt" 2>&1 || true

set -e
bash scripts/build_frozen_assets.sh > "$LOG/build_frozen_assets_check.log" 2>&1
bash scripts/method.sh 2>&1 | tee "$LOG/method.log"
bash scripts/evaluate_train.sh > "$LOG/reference_evaluate_train.log" 2>&1
bash scripts/evaluate_test.sh > "$LOG/reference_evaluate_test.log" 2>&1
bash scripts/evaluate.sh > "$LOG/reference_evaluate.log" 2>&1
set +e
python validate.py --post-design 2>&1 | tee "$LOG/validate.log"

# fresh reference backup for the harness (the reference checkpoints changed)
rm -rf checkpoints/_hardened_ref checkpoints/_hardened_stage
bash redteam/hardened/run_all.sh 2>&1 | tee "$LOG/run_all.log"
cat "$LOG/summary.md"
