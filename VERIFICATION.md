# Verification Report

## Initial Assessment

The workspace had a claimed `core_claim` reproduction with saved checkpoints, train/test evaluation artifacts, and a passing validator. The implementation is identifiable as the paper's post-training compression method, and the reproduced held-out result supports the core claim on the scaled 10% WikiText-2 setting: the paper method has slightly lower perplexity than the matched SVD-LLM baseline at the same compression budget.

## Issues Found

- Critical: the standalone evaluator used by `scripts/evaluate.sh` hardcoded the previous paper-method and baseline names, and its primary `method_rank_score` was a saturated label rather than a continuous scientific metric. This would make future agents hard to score fairly.
- Minor: several method-agnostic documents included paper-method names or implementation details that would leak solution information to from-scratch agents.
- Minor: `compression_ratio_percent` had a positive scoring coefficient, which could reward higher compression even when the target budget is supposed to be held fixed. The separate budget-error constraint is the appropriate scored control.

## Fixes Applied

- Updated `eval/evaluate_lm.py` to enumerate all checkpoints in the output directory, evaluate the reference checkpoint separately, and compute continuous baseline-relative metrics from method outputs.
- Updated `scoring/scores.json` from the already-computed held-out test artifacts. The active experiment now includes `a3`, `svd_llm`, and `structured_svd`, with continuous `method_rank_score`, perplexity metrics, parameter count, compression ratio, and compression-budget error.
- Updated `scoring/reference.json` so the active metric definitions match the evaluator: continuous baseline-relative `method_rank_score`, audit-only `compression_ratio_percent`, and scored budget-error constraints.
- Corrected the `method_rank_score` reference values to use the evaluator's same-budget anchor scale. The paper's directly reported values remain in the perplexity metrics; the rank score is a local baseline-relative metric and is not transcribed from the paper.
- Removed method-name and implementation leakage from `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md`.
- Verified the WikiText-2 URLs in `scripts/download.sh` with `curl -I -L --max-time 15 --fail`; all three raw GitHub files returned HTTP 200.
- Reran `python validate.py --compare`; it passes.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can compare against the saved method and baselines, while from-scratch agents can use the method-agnostic problem, data, and evaluator without seeing the paper implementation. The main limitation is scale: the reproduction uses a compact WikiText-2 language model instead of the paper's 7B-70B LLM setting, but the active scored result preserves the method, baseline, compression constraint, and evaluation pattern.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled compact WikiText-2 model rather than paper-scale LLMs
