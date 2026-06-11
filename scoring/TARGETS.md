# Evaluation Targets

## Primary: paper_llama31_8b_20pct_pretraining

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at the paper's 20% compression budget. The local reproduction uses the same experiment key as the paper's pretraining table so `validate.py --compare` can compare reproduced and reported WikiText-2 perplexity directly.

- **Primary metric**: `wikitext2_ppl` (lower is better)
- **Constraint metric**: `compression_ratio_percent` (reported so quality gains are not obtained by using a lower compression setting)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh checkpoints/a3_tiny` after compatible checkpoints exist

Local scaled runs may use a slightly lower compression ratio when the compact source model is too brittle at the paper's exact budget, but the constraint metric must still be reported for both A3 and SVD-LLM so same-budget comparisons remain visible.
