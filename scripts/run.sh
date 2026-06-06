#!/bin/bash
set -euo pipefail

cd /home/user

A3_STEPS="${A3_STEPS:-800}" \
A3_EVAL_BATCHES="${A3_EVAL_BATCHES:-40}" \
A3_CALIB_BATCHES="${A3_CALIB_BATCHES:-24}" \
A3_QK_RANK="${A3_QK_RANK:-29}" \
A3_VO_RANK="${A3_VO_RANK:-29}" \
A3_MLP_RANK="${A3_MLP_RANK:-461}" \
scripts/reproduce.sh
python validate.py --compare
