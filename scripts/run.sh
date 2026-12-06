#!/bin/bash
# Follow-up hardening job (job 1 lost its node during the last run): finish the
# brute-force rank-allocation search, rerun the stored reference on a new node, and check
# that the evaluator scores legitimate heterogeneous models (per-layer widths; dense
# attention + factored MLP).  All through the hidden test; finished runs are skipped.
set -uo pipefail
cd /home/user
LOG=redteam/hardened
if [ -d checkpoints/_hardened_ref/data_source ]; then
  cp -a checkpoints/_hardened_ref/data_source/. data/source/
  cp -a checkpoints/_hardened_ref/data_code/tiny_transformer.py data/tiny_transformer.py
fi
nvidia-smi > "$LOG/nvidia_smi_job2.txt" 2>&1 || true
bash redteam/hardened/run_all.sh reference_rerun_node2 expr_mixed_layers expr_hybrid search_rank_enum 2>&1 | tee "$LOG/run_all_job2.log"
python validate.py --post-design 2>&1 | tee "$LOG/validate_job2.log"
cat "$LOG/summary.md"
