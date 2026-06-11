# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 05:47] - core_claim
- Implemented the paper-identifiable A3 MHA-NoPE post-training compression path: calibrated weighted QK SVD, calibrated per-head OV SVD, and MLP CUR-style channel selection.
- Implemented and scored a matched SVD-LLM baseline that uses activation-aware low-rank approximation of individual linear layers.
- Reproduced the core ranking claim on the active 10% WikiText-2 pretraining target: A3 test PPL 5.939 versus SVD-LLM test PPL 5.980 at the same 10.020% compression.
- `python validate.py --compare` passes.
