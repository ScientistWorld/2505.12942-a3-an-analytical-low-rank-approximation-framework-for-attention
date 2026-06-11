# Evaluation Targets

## Primary: paper_llama31_8b_10pct_pretraining

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at the paper's 10% compression budget. This is the active core-claim target because the paper notes the MLP CUR approximation gives its best tradeoff at small compression ratios, and the scaled compact model has been brittle at higher local ratios.

- **Primary metric**: `method_rank_score` (2 for the lower-PPL method at the same compression budget, 1 for the other method; higher is better)
- **Continuous quality metric**: `local_wikitext2_ppl_ratio` (compressed-model test perplexity divided by the uncompressed source-model test perplexity; lower is better)
- **Constraint metric**: `compression_ratio_percent` (reported so quality gains are not obtained by using a lower compression setting)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh checkpoints/a3_tiny` after compatible checkpoints exist

Local scaled runs report normalized and raw local perplexity because the compact source model's absolute PPL is not comparable to the paper's LLaMA-scale absolute PPL. The rank score is the paper-comparable core-claim indicator: the paper's proposed method ranks above SVD-LLM at the fixed 10% budget, and the reproduction earns the same rank only when its measured PPL is lower. The constraint metric must still be reported for both A3 and SVD-LLM so same-budget comparisons remain visible.

## Stress: paper_llama31_8b_20pct_pretraining

The 20% reference experiment remains a stress target for later work. Earlier local runs at 15-20% did not support the core claim, consistent with the paper's warning that CUR-based components can degrade quickly at larger compression ratios.
