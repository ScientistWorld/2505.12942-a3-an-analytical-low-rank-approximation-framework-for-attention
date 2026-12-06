# Evaluation Targets

Both experiments are scored by `scripts/evaluate_test.sh` (hidden test, writes
`scoring/scores_test.json`). `scripts/evaluate_train.sh` runs the same protocol on the
validation split. Weights: 0.5 each.

## paper_llama31_8b_10pct_pretraining (weight 0.5)

Post-training compression of the frozen source to at least 10% fewer parameters (the
paper's Table 1 10% column, scaled).

- **Primary metric:** `method_rank_score`: the fixed same-budget SVD-LLM anchor's test
  perplexity divided by the method's. Above 1 beats the paper's main baseline.
- **Quality metrics:** `local_wikitext2_ppl_ratio` (vs the frozen source),
  `local_wikitext2_ppl`, `local_wikitext2_nll`, `local_wikitext2_p95_batch_nll`.
- **Constraints (pass/fail gates):** parameter count ≤ 754,214, and embeddings,
  LayerNorms and output head bit-identical to the frozen source. A failed gate, or a
  missing `checkpoints/cr10/<name>.pt`, gives the worst value (uniform model, PPL 257)
  in every metric. `scores_test.json["_audit"]` reports each checkpoint's parameter
  count and per-layer widths.

## paper_llama31_8b_20pct_pretraining (weight 0.5)

The same task at 20% (Table 1's 20% column, scaled): parameter cap 670,412,
checkpoints in `checkpoints/cr20/`, same metrics and gates. The paper's limitation
section identifies higher compression ratios as where its method degrades. This
experiment carries most of the gym's headroom.

## Not scored

The paper's C4/SlimPajama perplexities and its downstream accuracies (Table 2) cannot
be measured with the byte-level source model. Their values are kept for reference
under `_`-prefixed keys in `scoring/reference.json`.
