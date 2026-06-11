# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 05:45] - core_claim
- Implemented the paper-identifiable A3 MHA-NoPE algorithm: activation-weighted fused QK SVD, per-head OV SVD, and CUR-style MLP channel selection.
- Ran the matched 10% WikiText-2 reproduction job against the paper's SVD-LLM baseline.
- A3 achieved lower local test PPL than SVD-LLM at the same 10.020% compression budget, supporting the core claim in the scaled environment.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require additional datasets or downstream-task coverage beyond the minimum validated reproduction.
