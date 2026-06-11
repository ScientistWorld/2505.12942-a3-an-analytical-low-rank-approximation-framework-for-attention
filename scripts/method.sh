#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

cmd=(python -m method.run_reproduction \
  --data-dir data/downloads \
  --out-dir checkpoints/a3_tiny \
  --steps "${A3_STEPS:-1200}" \
  --batch-size "${A3_BATCH_SIZE:-32}" \
  --seq-len "${A3_SEQ_LEN:-128}" \
  --calib-batches "${A3_CALIB_BATCHES:-16}" \
  --eval-batches "${A3_EVAL_BATCHES:-80}" \
  --qk-rank "${A3_QK_RANK:-24}" \
  --vo-rank "${A3_VO_RANK:-24}" \
  --mlp-rank "${A3_MLP_RANK:-494}" \
  --svdllm-attn-rank "${SVDLLM_ATTN_RANK:-64}" \
  --svdllm-mlp-rank "${SVDLLM_MLP_RANK:-86}")

if [[ -n "${A3_GRID:-}" ]]; then
  cmd+=(--a3-grid "${A3_GRID}")
fi

if [[ "${A3_MLP_CUR_SCALE:-0}" == "1" ]]; then
  cmd+=(--mlp-cur-scale)
fi

"${cmd[@]}"
