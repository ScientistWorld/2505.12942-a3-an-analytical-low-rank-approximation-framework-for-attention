#!/bin/bash
set -euo pipefail

cd /home/user

A3_STEPS="${A3_STEPS:-800}" \
A3_EVAL_BATCHES="${A3_EVAL_BATCHES:-40}" \
A3_CALIB_BATCHES="${A3_CALIB_BATCHES:-12}" \
scripts/reproduce.sh
python validate.py --compare
