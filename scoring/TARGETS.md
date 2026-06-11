# Evaluation Targets

## Primary: paper_llama31_8b_10pct_pretraining

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at the paper's 10% compression budget. This is the active core-claim target because the paper notes the MLP CUR approximation gives its best tradeoff at small compression ratios, and the scaled compact model has been brittle at higher local ratios.

- **Primary metric**: `wikitext2_ppl_ratio` (compressed-model test perplexity divided by the uncompressed source-model test perplexity; lower is better)
- **Constraint metric**: `compression_ratio_percent` (reported so quality gains are not obtained by using a lower compression setting)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh checkpoints/a3_tiny` after compatible checkpoints exist

Local scaled runs report normalized perplexity because the compact source model's absolute PPL is not comparable to the paper's LLaMA-scale absolute PPL. The raw local test perplexities are retained in `scoring/scores.json` under `_local_test_ppl` for auditability, while the scored experiment uses the ratio so comparisons remain tied to each run's source model. The constraint metric must still be reported for both A3 and SVD-LLM so same-budget comparisons remain visible.

## Stress: paper_llama31_8b_20pct_pretraining

The 20% reference experiment remains a stress target for later work. Earlier local runs at 15-20% did not support the core claim, consistent with the paper's warning that CUR-based components can degrade quickly at larger compression ratios.
