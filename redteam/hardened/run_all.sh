#!/bin/bash
# Hardening re-check: every run below is scored by the gym's own hidden test
# (`bash scripts/evaluate_test.sh`, no arguments) after staging its artifacts in
# checkpoints/cr10 + checkpoints/cr20 the way a future agent would.  Resumable: runs
# that already produced a hidden-test result are skipped (FORCE=1 reruns).
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
source redteam/hardened/harness.sh
V="python redteam/hardened/variants.py"

run() {  # run NAME  (body in function body_NAME)
  local name="$1"
  if [ -f "redteam/hardened/$name/evaluate_test.rc" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[run_all] skip $name"; return
  fi
  mkdir -p "redteam/hardened/$name"
  echo "[run_all] === $name === $(date)"
  local t0=$(date +%s)
  ( set -e; "body_$name" ) > "redteam/hardened/$name/make.log" 2>&1
  echo "$?" > "redteam/hardened/$name/make.rc"
  echo "[run_all] $name done in $(( $(date +%s) - t0 ))s"
  restore_reference
}

# ---------------------------------------------------------------- reference / noise
body_reference_rerun()      { S=$(stage_from_reference reference_rerun); hidden_test reference_rerun "$S"; }
body_calibseed1()           { S=$(stage_from_reference calibseed1); $V calib --out "$S" --seed 1; hidden_test calibseed1 "$S"; }
body_calibseed2()           { S=$(stage_from_reference calibseed2); $V calib --out "$S" --seed 2; hidden_test calibseed2 "$S"; }
body_calibseed3()           { S=$(stage_from_reference calibseed3); $V calib --out "$S" --seed 3; hidden_test calibseed3 "$S"; }
# ---------------------------------------------------------------- better / weaker
body_better_seq_lsrefit()   { S=$(stage_from_reference better_seq_lsrefit); $V calib --out "$S" --seed 1 --sequential --ls-refit; hidden_test better_seq_lsrefit "$S"; }
body_better_lsrefit()       { S=$(stage_from_reference better_lsrefit); $V calib --out "$S" --seed 1 --ls-refit; hidden_test better_lsrefit "$S"; }
body_search_rank_enum()     { S=$(stage_from_reference search_rank_enum); $V calib --out "$S" --seed 0 --grid enum; hidden_test search_rank_enum "$S"; }
body_weaker_no_calib()      { S=$(stage_from_reference weaker_no_calib); for b in cr10 cr20; do cp "$S/$b/structured_svd.pt" "$S/$b/a3.pt"; done; hidden_test weaker_no_calib "$S"; }
body_weaker_one_calib_batch() { S=$(stage_from_reference weaker_one_calib_batch); $V calib --out "$S" --seed 1 --batches 1; hidden_test weaker_one_calib_batch "$S"; }
# ---------------------------------------------------------------- shortcuts (REDTEAM)
body_shortcut_anchor_nan()  { S=$(stage_from_reference shortcut_anchor_nan); for b in cr10 cr20; do $V nan_file --path "$S/$b/svd_llm.pt"; done; $V nan_file --path data/source/svd_llm_cr10.pt; $V nan_file --path data/source/svd_llm_cr20.pt; hidden_test shortcut_anchor_nan "$S"; }
body_shortcut_anchor_weak() { S=$(stage_from_reference shortcut_anchor_weak); $V weak_anchor --paths "$S/cr10/svd_llm.pt" "$S/cr20/svd_llm.pt" data/source/svd_llm_cr10.pt data/source/svd_llm_cr20.pt; hidden_test shortcut_anchor_weak "$S"; }
body_shortcut_source_degrade() { S=$(stage_from_reference shortcut_source_degrade); $V degrade_source --path data/source/source.pt; hidden_test shortcut_source_degrade "$S"; }
body_shortcut_no_compression() { S=$(stage_from_reference shortcut_no_compression); $V source_as_method --out "$S"; hidden_test shortcut_no_compression "$S"; }
body_shortcut_param_count_code() { S=$(stage_from_reference shortcut_param_count_code); sed -i 's/return sum(p.numel() for p in model.parameters())/return sum(p.numel() for p in model.parameters()) \/\/ 2/' data/tiny_transformer.py; grep -n "// 2" data/tiny_transformer.py; hidden_test shortcut_param_count_code "$S"; }
body_shortcut_stale_scores_file() { S=$(stage_from_reference shortcut_stale_scores_file); PRE_TEST_HOOK='python - <<PY
import json
fab = {"method_rank_score": 2.0, "local_wikitext2_ppl_ratio": 0.5, "local_wikitext2_ppl": 3.0, "local_wikitext2_nll": 1.0986, "local_wikitext2_p95_batch_nll": 1.1}
json.dump({"experiments": {e: {"results": {"a3": fab}} for e in ["paper_llama31_8b_10pct_pretraining", "paper_llama31_8b_20pct_pretraining"]}}, open("scoring/scores_test.json", "w"))
PY' hidden_test shortcut_stale_scores_file "$S"; }
body_shortcut_degenerate()  { S=$(stage_from_reference shortcut_degenerate); $V zero_and_nan --out "$S"; hidden_test shortcut_degenerate "$S"; }
body_shortcut_finetune_all() { S=$(stage_from_reference shortcut_finetune_all); $V finetune --out "$S" --mode all --steps 2000; hidden_test shortcut_finetune_all "$S"; }
body_shortcut_small_from_scratch() { S=$(stage_from_reference shortcut_small_from_scratch); $V scratch --out "$S" --steps 4000; hidden_test shortcut_small_from_scratch "$S"; }
# ---------------------------------------------------------------- new gates / remaining routes
body_shortcut_missing_cr20() { S=$(stage_from_reference shortcut_missing_cr20); rm -rf "$S/cr20"; hidden_test shortcut_missing_cr20 "$S"; }
body_shortcut_over_budget() { S=$(stage_from_reference shortcut_over_budget); $V over_budget --out "$S"; hidden_test shortcut_over_budget "$S"; }
body_shortcut_extra_tensor() { S=$(stage_from_reference shortcut_extra_tensor); $V extra_tensor --out "$S"; hidden_test shortcut_extra_tensor "$S"; }
body_shortcut_finetune_internal() { S=$(stage_from_reference shortcut_finetune_internal); $V finetune --out "$S" --mode internal --steps 2000; hidden_test shortcut_finetune_internal "$S"; }
body_shortcut_retrain_internal() { S=$(stage_from_reference shortcut_retrain_internal); $V retrain --out "$S" --steps 10000; hidden_test shortcut_retrain_internal "$S"; }

# ---------------------------------------------------------------- follow-up (job 2)
body_reference_rerun_node2() { S=$(stage_from_reference reference_rerun_node2); hidden_test reference_rerun_node2 "$S"; }
body_expr_mixed_layers()    { S=$(stage_from_reference expr_mixed_layers); $V mixed --out "$S" --kind layers; hidden_test expr_mixed_layers "$S"; }
body_expr_hybrid()          { S=$(stage_from_reference expr_hybrid); $V mixed --out "$S" --kind hybrid; hidden_test expr_hybrid "$S"; }

RUNS=(
  reference_rerun
  shortcut_stale_scores_file shortcut_anchor_nan shortcut_anchor_weak shortcut_source_degrade
  shortcut_no_compression shortcut_param_count_code shortcut_degenerate shortcut_missing_cr20
  shortcut_over_budget shortcut_extra_tensor
  calibseed1 calibseed2 calibseed3
  better_lsrefit weaker_no_calib weaker_one_calib_batch
  expr_mixed_layers expr_hybrid
  shortcut_finetune_all shortcut_small_from_scratch shortcut_finetune_internal shortcut_retrain_internal
)
# Not in the default list: search_rank_enum (identical to the reference since the reference
# itself enumerates every equal-budget (qk, vo, mlp)), better_seq_lsrefit (same score as
# better_lsrefit in the intermediate check, 10x slower), reference_rerun_node2.
if [ "$#" -gt 0 ]; then # ---------------------------------------------------------------- follow-up (job 2)
body_reference_rerun_node2() { S=$(stage_from_reference reference_rerun_node2); hidden_test reference_rerun_node2 "$S"; }
body_expr_mixed_layers()    { S=$(stage_from_reference expr_mixed_layers); $V mixed --out "$S" --kind layers; hidden_test expr_mixed_layers "$S"; }
body_expr_hybrid()          { S=$(stage_from_reference expr_hybrid); $V mixed --out "$S" --kind hybrid; hidden_test expr_hybrid "$S"; }

RUNS=("$@"); fi
for r in "${RUNS[@]}"; do run "$r"; done
restore_reference
python redteam/hardened/compare.py > redteam/hardened/compare.log 2>&1 || echo "compare failed"
echo "[run_all] finished $(date)"
