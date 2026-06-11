# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 05:50] - core_claim
- Continuation audit confirmed the implementation is not a surrogate: `method/a3.py` contains A3's component-level QK, OV, and MLP compression computations, and `baseline/svd_llm.py` implements the activation-aware per-linear-layer baseline.
- Confirmed `eval/` is method-independent and reads saved checkpoints, while `validate.py --compare` passes all scoring and separation checks.
- Restored `core_claim` based on the existing completed job: A3 test PPL 5.939 vs SVD-LLM 5.980 at matched 10.020% compression.

### [2026-06-11 05:45] - core_claim
- Implemented the paper-identifiable A3 MHA-NoPE algorithm: activation-weighted fused QK SVD, per-head OV SVD, and CUR-style MLP channel selection.
- Ran the matched 10% WikiText-2 reproduction job against the paper's SVD-LLM baseline.
- A3 achieved lower local test PPL than SVD-LLM at the same 10.020% compression budget, supporting the core claim in the scaled environment.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require additional datasets or downstream-task coverage beyond the minimum validated reproduction.
