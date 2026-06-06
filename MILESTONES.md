# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-06 19:55] - none
- Read the A3 paper and extracted the analytical QK, OV, and MLP compression procedures.
- Implemented the scaled reproduction environment and prepared the first compute job.

### [2026-06-06 20:34] - method_runs
- First compute job trained the compact source model, ran A3 QK/OV/MLP compression, ran the structured SVD baseline, and wrote checkpoints plus `scoring/scores.json`.
- The result did not support the core claim yet: at the 25% stress setting, A3 had worse WikiText-2 test perplexity than the same-shape baseline.
- Fixed the compressed attention scale handling and aligned scoring with the paper pretraining experiment key before rerunning at the paper's 10% compression budget.

### [2026-06-06 20:46] - method_runs
- Corrected 10% compression job completed and validated, with A3 WikiText-2 test perplexity 10.497.
- The comparison still did not support `core_claim` because the existing baseline was an invented fused-component SVD diagnostic, not the paper's SVD-LLM baseline.
- Added an actual activation-aware per-linear-layer SVD-LLM baseline with low-rank checkpoint loading for the next run.

## Stop Justification
- Completed at milestone `method_runs`.
