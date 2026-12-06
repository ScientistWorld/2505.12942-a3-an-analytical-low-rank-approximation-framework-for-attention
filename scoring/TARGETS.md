# Evaluation Targets

Both experiments are scored by `scripts/evaluate_test.sh` (hidden test, writes
`scoring/scores_test.json`). It runs every compressor `scripts/compressors/<name>.sh` on
two hidden source models with their own calibration windows, and averages each metric
over them. `scripts/evaluate_train.sh` runs the same protocol on the public source and
the WikiText-2 validation split. Weights: 0.5 each.

## paper_llama31_8b_10pct_pretraining (weight 0.5)

Post-training compression of each source to at least 10% fewer parameters (the paper's
Table 1 10% column, scaled).

- **Primary metric:** `method_rank_score`: the fixed same-budget SVD-LLM comparison
  model's test perplexity divided by the method's. Above 1 beats the paper's main
  baseline.
- **Quality metrics:** `local_wikitext2_ppl_ratio` (vs the uncompressed source),
  `local_wikitext2_ppl`, `local_wikitext2_nll`, `local_wikitext2_p95_batch_nll`.
- **Constraints (pass/fail gates):**
  - parameter count ≤ 754,214;
  - embeddings, LayerNorms and output head bit-identical to the source;
  - the compressor exits with status 0 and writes its output for every source.

  A failed gate on any source gives the worst value (uniform model, PPL 257) in every
  metric. `scores_test.json["_audit"]` reports each output's parameter count and
  per-layer widths; `["_per_instance"]` reports the metrics per hidden source.

## paper_llama31_8b_20pct_pretraining (weight 0.5)

The same task at 20% (Table 1's 20% column, scaled): parameter cap 670,412, same
metrics and gates. The paper's limitation section identifies higher compression ratios
as where its method degrades. This experiment carries most of the gym's headroom.

## Not scored

The paper's C4/SlimPajama perplexities and its downstream accuracies (Table 2) cannot
be measured with the byte-level source models. Their values are kept for reference
under `_`-prefixed keys in `scoring/reference.json`.
