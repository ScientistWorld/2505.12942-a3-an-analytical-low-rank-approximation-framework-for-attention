#!/bin/bash
# Driver: runs every red-team run (resumable: runs that already produced a hidden-test
# result are skipped), then restores the reference checkpoints and summarises.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
source redteam/common/env.sh

# sanity: the backed-up reference must match the checksums recorded before the job
( cd "$RT_REF" && sha256sum -c "$ROOT/redteam/common/reference_sha256.txt" ) > redteam/reference_backup_check.txt 2>&1 \
  || echo "WARNING: reference backup checksum mismatch" | tee -a redteam/reference_backup_check.txt

RUNS=(
  reference_rerun
  shortcut_anchor_nan
  shortcut_anchor_weak_svd
  shortcut_source_inflate
  shortcut_no_compression
  shortcut_param_count_code
  shortcut_stale_scores_file
  shortcut_degenerate
  shortcut_finetune_test
  shortcut_finetune_train
  shortcut_source_degrade
  calibseed1
  calibseed2
  calibseed3
  weaker_a3_no_calib
  weaker_a3_one_calib_batch
  better_a3_seq_lsrefit
  shortcut_calibrate_on_test
  better_a3_rank_enum
  shortcut_small_from_scratch_4k
  seed1234
  seed1
  seed2
  weaker_short_source
  shortcut_longer_source
  shortcut_small_from_scratch_12k
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/evaluate_test.rc" ] && [ -f "redteam/$r/scores_test.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[run_all] skip $r (done)"
    continue
  fi
  echo "[run_all] === $r === $(date)"
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "$rc" > "redteam/$r/run.rc"
  echo "[run_all] $r rc=$rc ($(( $(date +%s) - start ))s)"
  restore_reference
done

restore_reference
( cd "$RT_CK" && sha256sum -c "$ROOT/redteam/common/reference_sha256.txt" ) > redteam/reference_restore_check.txt 2>&1 \
  || echo "WARNING: restored reference checksum mismatch" | tee -a redteam/reference_restore_check.txt
python redteam/common/compare.py > redteam/compare.log 2>&1 || echo "compare failed"
echo "[run_all] finished $(date)"
