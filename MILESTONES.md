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
