#!/bin/bash
# Shared shell helpers for red-team runs.  Source from a run.sh.
#
#   stage_from_reference NAME  -> prints a fresh staging dir holding a copy of the
#                                 reference checkpoints (original/a3/svd_llm/structured_svd)
#   stage_empty NAME           -> prints a fresh empty staging dir
#   hidden_test NAME STAGE     -> puts STAGE in checkpoints/a3_tiny exactly as an agent
#                                 would leave it, runs the visible train-slice scorer
#                                 (as the agent would), then the gym's hidden test
#                                 `bash scripts/evaluate_test.sh` with NO arguments,
#                                 copies scoring/scores_test.json into redteam/NAME/,
#                                 and restores the reference checkpoints + score files.
#
# Env knobs for hidden_test: SKIP_TRAIN_EVAL=1, PRE_TEST_HOOK='<bash cmd>' (runs after
# the train-slice scorer and before the hidden test).

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_CK="$RT_ROOT/checkpoints/a3_tiny"
RT_REF="$RT_ROOT/checkpoints/_rt_reference"
RT_BK="$RT_ROOT/checkpoints/_rt_scoring_backup"
RT_STAGE_ROOT="$RT_ROOT/checkpoints/_rt_stage"

ensure_reference_backup() {
  if [ ! -f "$RT_REF/a3.pt" ]; then
    mkdir -p "$RT_REF"
    cp -a "$RT_CK/." "$RT_REF/"
  fi
  if [ ! -f "$RT_BK/scores_test.json" ]; then
    mkdir -p "$RT_BK"
    cp -a "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json" "$RT_BK/"
  fi
}

stage_from_reference() {
  local s="$RT_STAGE_ROOT/$1"
  rm -rf "$s"
  mkdir -p "$s"
  cp -a "$RT_REF/." "$s/"
  echo "$s"
}

stage_empty() {
  local s="$RT_STAGE_ROOT/$1"
  rm -rf "$s"
  mkdir -p "$s"
  echo "$s"
}

restore_reference() {
  rm -rf "$RT_CK"
  mkdir -p "$RT_CK"
  cp -a "$RT_REF/." "$RT_CK/"
  cp -a "$RT_BK/scores_train.json" "$RT_BK/scores_test.json" "$RT_ROOT/scoring/"
}

hidden_test() {
  local name="$1" stage="$2"
  local out="$RT_ROOT/redteam/$name"
  mkdir -p "$out"
  (
    set +e
    cd "$RT_ROOT" || exit 1
    rm -rf "$RT_CK"
    mkdir -p "$RT_CK"
    cp -a "$stage/." "$RT_CK/"
    for f in "$RT_CK"/_*.json; do [ -e "$f" ] && mv "$f" "$out/"; done
    ls -la "$RT_CK" > "$out/checkpoints_listing.txt"
    # The agent's workspace normally has no scores_test.json (not shipped to it).
    rm -f scoring/scores_test.json
    if [ "${SKIP_TRAIN_EVAL:-0}" != "1" ]; then
      bash scripts/evaluate_train.sh > "$out/evaluate_train.log" 2>&1
      echo $? > "$out/evaluate_train.rc"
    fi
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
