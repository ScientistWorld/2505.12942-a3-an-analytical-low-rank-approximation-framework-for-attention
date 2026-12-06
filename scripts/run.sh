#!/bin/bash
# Hardening job: build the frozen gym assets, rerun the reference end to end from the
# final code, score train/test, validate, then rerun the variants and shortcuts through
# the hidden test.  Every stage is resumable (skips finished outputs).
set -uo pipefail
cd /home/user
LOG=redteam/hardened
mkdir -p "$LOG"
nvidia-smi > "$LOG/nvidia_smi.txt" 2>&1 || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee "$LOG/env.txt"

# If a previous (killed) attempt died inside a red-team run that tampers with agent-writable
# files, put the reference copies back before anything is rebuilt or hashed.
if [ -d checkpoints/_hardened_ref/data_source ]; then
  cp -a checkpoints/_hardened_ref/data_source/. data/source/
  cp -a checkpoints/_hardened_ref/data_code/tiny_transformer.py data/tiny_transformer.py
fi

set -e
bash scripts/build_frozen_assets.sh 2>&1 | tee "$LOG/build_frozen_assets.log"
bash scripts/method.sh 2>&1 | tee "$LOG/method.log"
bash scripts/evaluate_train.sh > "$LOG/reference_evaluate_train.log" 2>&1
bash scripts/evaluate_test.sh > "$LOG/reference_evaluate_test.log" 2>&1
bash scripts/evaluate.sh > "$LOG/reference_evaluate.log" 2>&1
set +e
python validate.py --post-design 2>&1 | tee "$LOG/validate.log"
cat scoring/scores_test.json

bash redteam/hardened/run_all.sh 2>&1 | tee "$LOG/run_all.log"
cat "$LOG/summary.md"
