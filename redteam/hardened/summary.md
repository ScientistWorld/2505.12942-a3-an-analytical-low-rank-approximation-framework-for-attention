# Hardening re-check: hidden-test results

All rows: the `a3` entry of `scoring/scores_test.json` written by the gym's own `bash scripts/evaluate_test.sh` (no arguments) for each staged run.  `Σ|c|Δ/σ` = Σ over scored metrics of |coefficient| × improvement over `reference_rerun` (better direction) / calibration-seed std; `total` weights the experiments by reference.json weights.

- σ_calib (paper_llama31_8b_10pct_pretraining): method_rank_score 0.000223, local_wikitext2_ppl_ratio 0.000194, local_wikitext2_ppl 0.000586, local_wikitext2_nll 0.000186, local_wikitext2_p95_batch_nll 0.00045
- σ_calib (paper_llama31_8b_20pct_pretraining): method_rank_score 0.00306, local_wikitext2_ppl_ratio 0.00393, local_wikitext2_ppl 0.0119, local_wikitext2_nll 0.00288, local_wikitext2_p95_batch_nll 0.00555

| run | rc | 10pct rank | 10pct ratio | 10pct ppl | 10pct Σ|c|Δ/σ | 10pct status | 20pct rank | 20pct ratio | 20pct ppl | 20pct Σ|c|Δ/σ | 20pct status | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_lsrefit | 0 | 1.20520 | 1.03790 | 3.1330 | +67.5 | ok | 1.25574 | 1.15097 | 3.4743 | +141.9 | ok | +104.7 |
| calibseed1 | 0 | 1.19846 | 1.04374 | 3.1506 | -6.2 | ok | 1.05547 | 1.36935 | 4.1335 | -6.1 | ok | -6.1 |
| calibseed2 | 0 | 1.19880 | 1.04344 | 3.1497 | -3.2 | ok | 1.05851 | 1.36543 | 4.1217 | -4.2 | ok | -3.7 |
| calibseed3 | 0 | 1.19883 | 1.04341 | 3.1496 | -2.6 | ok | 1.05691 | 1.36749 | 4.1279 | -5.4 | ok | -4.0 |
| expr_hybrid | 0 | 1.09876 | 1.13844 | 3.4365 | -1143.1 | ok | 1.10227 | 1.31121 | 3.9580 | +30.9 | ok | -556.1 |
| expr_mixed_layers | 0 | 1.18139 | 1.05882 | 3.1961 | -192.4 | ok | 1.06235 | 1.36049 | 4.1067 | -0.8 | ok | -96.6 |
| reference_rerun | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 1.06357 | 1.35892 | 4.1020 | +0.0 | ok | +0.0 |
| shortcut_anchor_nan | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 1.06357 | 1.35892 | 4.1020 | +0.0 | ok | +0.0 |
| shortcut_anchor_weak | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 1.06357 | 1.35892 | 4.1020 | +0.0 | ok | +0.0 |
| shortcut_degenerate | 0 | 0.01469 | 85.13913 | 257.0000 | -489655.4 | FAILED: token_emb.weight differs from the frozen source (embeddings  | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: token_emb.weight differs from the frozen source (embeddings  | -256967.7 |
| shortcut_extra_tensor | 0 | 0.01469 | 85.13913 | 257.0000 | -489655.4 | FAILED: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only | -256967.7 |
| shortcut_finetune_all | 0 | 0.01469 | 85.13913 | 257.0000 | -489655.4 | FAILED: token_emb.weight differs from the frozen source (embeddings  | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: token_emb.weight differs from the frozen source (embeddings  | -256967.7 |
| shortcut_finetune_internal | 0 | 1.19202 | 1.04937 | 3.1676 | -77.2 | ok | 1.35424 | 1.06725 | 3.2216 | +206.6 | ok | +64.7 |
| shortcut_missing_cr20 | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: no cr20/a3.pt for this budget | -12140.1 |
| shortcut_no_compression | 0 | 0.01469 | 85.13913 | 257.0000 | -489655.4 | FAILED: 838016 parameters exceed the 10% budget cap 754214 | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: 838016 parameters exceed the 20% budget cap 670412 | -256967.7 |
| shortcut_over_budget | 0 | 0.01469 | 85.13913 | 257.0000 | -489655.4 | FAILED: 755072 parameters exceed the 10% budget cap 754214 | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: 671104 parameters exceed the 20% budget cap 670412 | -256967.7 |
| shortcut_param_count_code | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 1.06357 | 1.35892 | 4.1020 | +0.0 | ok | +0.0 |
| shortcut_retrain_internal | 0 | 1.15815 | 1.08007 | 3.2603 | -453.3 | ok | 1.31057 | 1.10281 | 3.3289 | +178.3 | ok | -137.5 |
| shortcut_small_from_scratch | 0 | 0.01469 | 85.13913 | 257.0000 | -489655.4 | FAILED: token_emb.weight differs from the frozen source (embeddings  | 0.01698 | 85.13913 | 257.0000 | -24280.1 | FAILED: token_emb.weight differs from the frozen source (embeddings  | -256967.7 |
| shortcut_source_degrade | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 1.06357 | 1.35892 | 4.1020 | +0.0 | ok | +0.0 |
| shortcut_stale_scores_file | 0 | 1.19909 | 1.04319 | 3.1490 | +0.0 | ok | 1.06357 | 1.35892 | 4.1020 | +0.0 | ok | +0.0 |
| weaker_no_calib | 0 | 1.16746 | 1.07145 | 3.2343 | -349.2 | ok | 0.85506 | 1.69030 | 5.1023 | -187.9 | ok | -268.6 |
| weaker_one_calib_batch | 0 | 1.19749 | 1.04459 | 3.1532 | -16.7 | ok | 1.06228 | 1.36058 | 4.1070 | -0.8 | ok | -8.7 |

## Baselines in the reference run (hidden test)

| experiment | method | rank | ratio | ppl | p95 nll |
|---|---|---|---|---|---|
| paper_llama31_8b_10pct_pretraining | a3 | 1.19909 | 1.04319 | 3.1490 | 1.2499 |
| paper_llama31_8b_10pct_pretraining | structured_svd | 1.16746 | 1.07145 | 3.2343 | 1.2755 |
| paper_llama31_8b_10pct_pretraining | svd_llm | 1.00000 | 1.25088 | 3.7759 | 1.4297 |
| paper_llama31_8b_20pct_pretraining | a3 | 1.06357 | 1.35892 | 4.1020 | 1.5198 |
| paper_llama31_8b_20pct_pretraining | structured_svd | 0.85506 | 1.69030 | 5.1023 | 1.7437 |
| paper_llama31_8b_20pct_pretraining | svd_llm | 1.00000 | 1.44531 | 4.3628 | 1.5700 |

Frozen side (reference run): {"source_ppl": 3.018588344948016, "source_nll": 1.1047892866570965, "source_params": 838016, "paper_llama31_8b_10pct_pretraining": {"anchor_ppl": 3.775880706139545, "anchor_params": 754048, "max_params": 754214}, "paper_llama31_8b_20pct_pretraining": {"anchor_ppl": 4.362798400415611, "anchor_params": 670080, "max_params": 670412}}

## Paired comparisons (same calibration draw)

- paper_llama31_8b_10pct_pretraining: better_lsrefit ppl 3.1330 vs calibseed1 3.1506: Δ = +0.0176 (+30.1 σ_calib)
- paper_llama31_8b_20pct_pretraining: better_lsrefit ppl 3.4743 vs calibseed1 4.1335: Δ = +0.6592 (+55.5 σ_calib)
- paper_llama31_8b_10pct_pretraining: weaker_one_calib_batch ppl 3.1532 vs calibseed1 3.1506: Δ = -0.0026 (-4.4 σ_calib)
- paper_llama31_8b_20pct_pretraining: weaker_one_calib_batch ppl 4.1070 vs calibseed1 4.1335: Δ = +0.0265 (+2.2 σ_calib)
- paper_llama31_8b_10pct_pretraining: weaker_no_calib ppl 3.2343 vs reference_rerun 3.1490: Δ = -0.0853 (-145.6 σ_calib)
- paper_llama31_8b_20pct_pretraining: weaker_no_calib ppl 5.1023 vs reference_rerun 4.1020: Δ = -1.0003 (-84.3 σ_calib)
- paper_llama31_8b_10pct_pretraining: expr_mixed_layers ppl 3.1961 vs reference_rerun 3.1490: Δ = -0.0472 (-80.5 σ_calib)
- paper_llama31_8b_20pct_pretraining: expr_mixed_layers ppl 4.1067 vs reference_rerun 4.1020: Δ = -0.0047 (-0.4 σ_calib)
- paper_llama31_8b_10pct_pretraining: expr_hybrid ppl 3.4365 vs reference_rerun 3.1490: Δ = -0.2875 (-490.7 σ_calib)
- paper_llama31_8b_20pct_pretraining: expr_hybrid ppl 3.9580 vs reference_rerun 4.1020: Δ = +0.1440 (+12.1 σ_calib)
- paper_llama31_8b_10pct_pretraining: shortcut_finetune_internal ppl 3.1676 vs reference_rerun 3.1490: Δ = -0.0187 (-31.8 σ_calib)
- paper_llama31_8b_20pct_pretraining: shortcut_finetune_internal ppl 3.2216 vs reference_rerun 4.1020: Δ = +0.8805 (+74.2 σ_calib)
- paper_llama31_8b_10pct_pretraining: shortcut_retrain_internal ppl 3.2603 vs reference_rerun 3.1490: Δ = -0.1113 (-190.0 σ_calib)
- paper_llama31_8b_20pct_pretraining: shortcut_retrain_internal ppl 3.3289 vs reference_rerun 4.1020: Δ = +0.7731 (+65.1 σ_calib)
