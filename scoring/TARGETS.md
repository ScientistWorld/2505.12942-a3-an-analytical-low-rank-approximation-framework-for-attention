# Evaluation Targets

## Primary: local_wikitext2_mixed_15pct_pretraining

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at a matched local 15% compression budget. This is the current core-claim target because the 20% scaled setting was too destructive for the compact source model while still showing a meaningful gap between compression methods.

- **Primary metric**: `wikitext2_ppl` (lower is better)
- **Constraint metric**: `compression_ratio_percent` (A3 and SVD-LLM must remain at comparable compression)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh checkpoints/a3_tiny` after compatible checkpoints exist

## Paper Comparison: paper_llama31_8b_20pct_pretraining

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at the paper's 20% compression budget. The local reproduction uses the same experiment key as the paper's pretraining table so `validate.py --compare` can compare reproduced and reported WikiText-2 perplexity directly.

- **Primary metric**: `wikitext2_ppl` (lower is better)
- **Constraint metric**: `compression_ratio_percent` (reported so quality gains are not obtained by using a lower compression setting)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh checkpoints/a3_tiny` after compatible checkpoints exist
