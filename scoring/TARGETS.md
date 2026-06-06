# Evaluation Targets

## Primary: tiny_wikitext2_post_training_compression

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at a fixed internal-dimension reduction budget.

- **Primary metric**: `test_ppl` (lower is better)
- **Supporting metric**: `valid_ppl` (lower is better)
- **Constraint metrics**: `param_count_M` and `compression_ratio_percent` (reported so quality gains are not obtained by using a larger model or lower compression)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh checkpoints/a3_tiny` after compatible checkpoints exist
