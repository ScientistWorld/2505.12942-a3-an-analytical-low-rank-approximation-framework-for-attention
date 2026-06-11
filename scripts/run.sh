#!/bin/bash
set -euo pipefail

cd /home/user

A3_EXPERIMENT="${A3_EXPERIMENT:-paper_llama31_8b_10pct_pretraining}" \
A3_STEPS="${A3_STEPS:-4000}" \
A3_EVAL_BATCHES="${A3_EVAL_BATCHES:-80}" \
A3_CALIB_BATCHES="${A3_CALIB_BATCHES:-64}" \
A3_QK_RANK="${A3_QK_RANK:-24}" \
A3_VO_RANK="${A3_VO_RANK:-24}" \
A3_MLP_RANK="${A3_MLP_RANK:-494}" \
A3_GRID="${A3_GRID:-22,22,510;24,24,494;26,26,478;28,28,462;30,30,446;32,32,430}" \
A3_MLP_CUR_SCALE="${A3_MLP_CUR_SCALE:-0}" \
SVDLLM_ATTN_RANK="${SVDLLM_ATTN_RANK:-64}" \
SVDLLM_MLP_RANK="${SVDLLM_MLP_RANK:-86}" \
scripts/reproduce.sh
python validate.py --compare
