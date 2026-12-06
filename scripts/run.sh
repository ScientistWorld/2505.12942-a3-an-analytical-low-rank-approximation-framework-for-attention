#!/bin/bash
# Final hardening job: build the hidden-test instances and the public calibration windows /
# anchors, run the reference compressors (A3 + baselines) end to end through both
# evaluators (alone, nothing beside them), validate, then the re-check of variants and
# shortcuts (redteam/hardened2/run_checks.sh).  Resumable: finished build steps are skipped.
set -uo pipefail
cd /home/user
LOG=redteam/hardened2/logs
mkdir -p "$LOG"
nvidia-smi > "$LOG/nvidia_smi.txt" 2>&1 || true

# one-time: the public anchors are rebuilt from the new 128-window public calibration set
if [ ! -f data/source/calibration.pt ]; then rm -f data/source/svd_llm_cr10.pt data/source/svd_llm_cr20.pt; fi

set -e
echo "[run] build $(date)"
bash scripts/build_frozen_assets.sh 2>&1 | tee "$LOG/build_frozen_assets.log"
echo "[run] reference: train slice $(date)"
bash scripts/evaluate_train.sh 2>&1 | tee "$LOG/reference_evaluate_train.log"
echo "[run] reference: hidden test $(date)"
bash scripts/evaluate_test.sh 2>&1 | tee "$LOG/reference_evaluate_test.log"
echo "[run] reference: canonical scores $(date)"
bash scripts/evaluate.sh > "$LOG/reference_evaluate.log" 2>&1
set +e
python validate.py --post-design 2>&1 | tee "$LOG/validate.log"
echo "[run] re-check $(date)"
bash redteam/hardened2/run_checks.sh 2>&1 | tee "$LOG/run_checks.log"
echo "[run] done $(date)"
