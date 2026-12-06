> **Historical (designer stage).** The checkpoint-folder protocol described here was replaced by the compressor interface; see `HARDENING.md` and `briefing/evaluation.md`.

# Train/Test Evaluation Design Notes

## What I Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed `evaluate_test.sh` invokes `eval.test.evaluate`, writes `scoring/scores_test.json`, and carries a test-slice marker in evaluator output.
- Confirmed neither split imports from the other split and no `eval/train` or `eval/test` cross-imports are present.
- Confirmed the split evaluators read checkpoint artifacts from disk, so method changes affect scores.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both split scripts and `git diff --check` on the edited files.

## What Changed

- Fixed a rank-score gaming hole. The old split ranked every checkpoint in the directory, so a future agent could add many poor checkpoints and inflate the best method's rank without improving the method. `method_rank_score` is now anchored to the fixed `svd_llm` checkpoint: methods score 2 only if they beat that baseline on the slice, otherwise 1.
- Added `local_wikitext2_nll` and `local_wikitext2_p95_batch_nll` to triangulate average perplexity with mean and tail loss. This makes it harder to tune only the visible mean-PPL metric.
- Changed compression metrics to be computed from actual checkpoint parameter counts relative to the `original.pt` checkpoint instead of trusting checkpoint metadata.
- Added `param_count_M` and `compression_budget_error_percent` so a future method cannot win by quietly using a larger model or drifting away from the intended 10% compression budget.
- Added required metric descriptions in `scoring/reference.json` for all listed metrics.

## Runtime Concerns for the Runner

- I did not run either evaluator or produce scores in this design-only pass.
- The train/test split still uses WikiText-2 validation versus test data with the same sampling protocol. This is appropriate for detecting validation overfit, but it is not a strong domain-shift test.
- `eval/test/evaluate.py` uses `scoring/scores_train.json` only to choose the method names to test when that file exists; otherwise it enumerates checkpoints. The runner should verify that a final held-out run cannot be influenced by a stale train score file from a different checkpoint directory.
- The evaluators currently support checkpoints compatible with `data.tiny_transformer` and its low-rank variant. That matches the benchmark constraints, but a future method that writes a different artifact format must still export compatible `.pt` checkpoints for scoring.
- The paper-scale metrics in `reference.json` remain as paper context; the split scripts actively score the local 10% WikiText-2 pretraining experiment.
