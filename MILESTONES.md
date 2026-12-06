# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 05:47] - core_claim
- Implemented the paper-identifiable A3 MHA-NoPE post-training compression path: calibrated weighted QK SVD, calibrated per-head OV SVD, and MLP CUR-style channel selection.
- Implemented and scored a matched SVD-LLM baseline that uses activation-aware low-rank approximation of individual linear layers.
- Reproduced the core ranking claim on the active 10% WikiText-2 pretraining target: A3 test PPL 5.939 versus SVD-LLM test PPL 5.980 at the same 10.020% compression.
- `python validate.py --compare` passes.

### [2026-06-11 06:10] - method_runs
- Continuing-agent audit reset the active milestone to `method_runs` pending verification of the current evaluator output format inside the container.
- Code audit found the implementation is paper-identifiable, but the latest tracked `scores.json` format needs a fresh evaluator run from saved checkpoints before restoring `core_claim`.

### [2026-06-11 06:15] - core_claim
- CPU audit job `176c87fd-c09` reran the current method-independent evaluator from saved checkpoints and regenerated `scoring/scores.json`.
- Validation passed inside the container with import-separation checks clean.
- Restored `core_claim`: A3 test PPL 5.939 versus SVD-LLM test PPL 5.980 at the same 10.020% compression on the active 10% WikiText-2 target.

### [2026-06-11 07:00] - core_claim
- Final verification kept the milestone at `core_claim`.
- Fixed the standalone evaluator to enumerate arbitrary method checkpoints and score continuous baseline-relative quality instead of saturated method labels.
- Cleaned method leakage from method-agnostic documentation and reran `python validate.py --compare` successfully.

### [2026-06-11 06:30] - core_claim
- Packaging audit kept the milestone at `core_claim`.
- Rewired `scripts/evaluate.sh` to use the held-out test evaluator and write canonical `scoring/scores.json`.
- Removed an unscored stress setting from target documentation and removed tracked generated trajectory logs.
- Submitted a CPU verification job to rerun evaluation through the fixed public path.

### [2026-06-11 06:33] - core_claim
- Final verification kept the milestone at `core_claim`.
- Confirmed the active public evaluator and scoring files pass `python validate.py --compare`.
- Verified all WikiText-2 URLs in `scripts/download.sh` return HTTP 200.
- Updated `scripts/reproduce.sh` to regenerate train, test, canonical scores, and validation end-to-end.

### [2026-12-06] - core_claim (final hardening)
- The hidden test now runs each method's compressor (`scripts/compressors/<name>.sh`) on two hidden source models (same recipe, own seeds, relabelled token ids) with evaluator-held calibration windows; `eval/test/` is unreadable while compressors run.
- Reference A3 on the hidden test: rank 1.1742 / 1.0319 (10% / 20%) over the same-budget SVD-LLM; A3 beats SVD-LLM on every hidden instance at both budgets. Details in `HARDENING.md`.
