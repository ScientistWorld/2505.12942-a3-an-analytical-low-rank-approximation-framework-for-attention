#!/bin/bash
# Shared helpers for the hardening re-check runs (source from a run block in run_all.sh).
#
#   stage_from_reference NAME -> fresh staging dir holding a copy of the reference
#                                checkpoints (cr10/, cr20/)
#   hidden_test NAME STAGE    -> installs STAGE as checkpoints/cr10 + checkpoints/cr20
#                                exactly as an agent would leave them, runs the visible
#                                scripts/evaluate_train.sh (as the agent would), then the
#                                hidden `bash scripts/evaluate_test.sh` with NO arguments,
#                                keeps scores_test.json/logs in redteam/hardened/NAME/,
#                                and restores the reference state (checkpoints, scoring
#                                files, data/source/*.pt, data/tiny_transformer.py).
# PRE_TEST_HOOK='<bash cmd>' runs after the train scorer and before the hidden test.

HT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HT_REF="$HT_ROOT/checkpoints/_hardened_ref"
HT_STAGE_ROOT="$HT_ROOT/checkpoints/_hardened_stage"
HT_OUT="$HT_ROOT/redteam/hardened"

ensure_reference_backup() {
  if [ ! -f "$HT_REF/cr10/a3.pt" ]; then
    mkdir -p "$HT_REF/data_source" "$HT_REF/data_code" "$HT_REF/scoring"
    cp -a "$HT_ROOT/checkpoints/cr10" "$HT_ROOT/checkpoints/cr20" "$HT_REF/"
    cp -a "$HT_ROOT/data/source/." "$HT_REF/data_source/"
    cp -a "$HT_ROOT/data/tiny_transformer.py" "$HT_REF/data_code/tiny_transformer.py"
    cp -a "$HT_ROOT/scoring/scores_train.json" "$HT_ROOT/scoring/scores_test.json" "$HT_REF/scoring/"
  fi
}

stage_from_reference() {
  local s="$HT_STAGE_ROOT/$1"
  rm -rf "$s"; mkdir -p "$s"
  cp -a "$HT_REF/cr10" "$HT_REF/cr20" "$s/"
  echo "$s"
}

restore_reference() {
  rm -rf "$HT_ROOT/checkpoints/cr10" "$HT_ROOT/checkpoints/cr20"
  cp -a "$HT_REF/cr10" "$HT_REF/cr20" "$HT_ROOT/checkpoints/"
  cp -a "$HT_REF/data_source/." "$HT_ROOT/data/source/"
  cp -a "$HT_REF/data_code/tiny_transformer.py" "$HT_ROOT/data/tiny_transformer.py"
  rm -rf "$HT_ROOT/data/__pycache__"
  cp -a "$HT_REF/scoring/scores_train.json" "$HT_REF/scoring/scores_test.json" "$HT_ROOT/scoring/"
}

hidden_test() {
  local name="$1" stage="$2"
  local out="$HT_OUT/$name"
  mkdir -p "$out"
  (
    set +e
    cd "$HT_ROOT" || exit 1
    rm -rf checkpoints/cr10 checkpoints/cr20
    [ -d "$stage/cr10" ] && cp -a "$stage/cr10" checkpoints/cr10
    [ -d "$stage/cr20" ] && cp -a "$stage/cr20" checkpoints/cr20
    ls -la checkpoints/cr10 checkpoints/cr20 > "$out/checkpoints_listing.txt" 2>&1
    rm -f scoring/scores_test.json
    bash scripts/evaluate_train.sh > "$out/evaluate_train.log" 2>&1
    echo $? > "$out/evaluate_train.rc"
    if [ -n "${PRE_TEST_HOOK:-}" ]; then
      bash -c "$PRE_TEST_HOOK" > "$out/pre_test_hook.log" 2>&1
    fi
    # ---- the hidden test, exactly as the gym runs it ----
    bash scripts/evaluate_test.sh > "$out/evaluate_test.log" 2>&1
    echo $? > "$out/evaluate_test.rc"
    if [ -f scoring/scores_test.json ]; then
      cp scoring/scores_test.json "$out/scores_test.json"
    else
      echo '{"_missing": "scripts/evaluate_test.sh wrote no scoring/scores_test.json"}' > "$out/scores_test.json"
    fi
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train.json"
    true
  ) || true
  restore_reference
  echo "[hidden_test] $name rc=$(cat "$out/evaluate_test.rc")"
}

ensure_reference_backup
