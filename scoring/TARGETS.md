# Evaluation Targets

## Primary: paper_llama31_8b_10pct_pretraining

Tests whether a post-training compressed language model preserves held-out WikiText-2 language-modeling quality at the paper's 10% compression budget. This is the active core-claim target because the scaled compact model becomes brittle at higher local ratios.

- **Primary metric**: `method_rank_score` (baseline-relative held-out perplexity ratio at the same compression budget; higher is better)
- **Continuous quality metric**: `local_wikitext2_ppl_ratio` (compressed-model test perplexity divided by the uncompressed source-model test perplexity; lower is better)
- **Constraint metrics**: `compression_budget_error_percent` (scored budget adherence; lower is better) and `compression_ratio_percent` (reported for audit)
- **How to run**: `scripts/reproduce.sh`, or `scripts/evaluate.sh <checkpoint_dir>` after compatible checkpoints exist

Local scaled runs report normalized and raw local perplexity because the compact source model's absolute PPL is not comparable to the paper-scale absolute PPL. The rank score is the paper-comparable core-claim indicator: a method earns a value above 1 only when its measured held-out PPL is lower than the fixed baseline at the same budget. Constraint metrics must still be reported so same-budget comparisons remain visible.
