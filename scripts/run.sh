#!/bin/bash
set -euo pipefail

cd /home/user

A3_EXPERIMENT="${A3_EXPERIMENT:-local_wikitext2_mixed_15pct_pretraining}" \
A3_STEPS="${A3_STEPS:-4000}" \
A3_EVAL_BATCHES="${A3_EVAL_BATCHES:-80}" \
A3_CALIB_BATCHES="${A3_CALIB_BATCHES:-64}" \
A3_QK_RANK="${A3_QK_RANK:-20}" \
A3_VO_RANK="${A3_VO_RANK:-20}" \
A3_MLP_RANK="${A3_MLP_RANK:-486}" \
A3_MLP_CUR_SCALE="${A3_MLP_CUR_SCALE:-0}" \
SVDLLM_ATTN_RANK="${SVDLLM_ATTN_RANK:-64}" \
SVDLLM_MLP_RANK="${SVDLLM_MLP_RANK:-78}" \
scripts/reproduce.sh
python validate.py --compare
