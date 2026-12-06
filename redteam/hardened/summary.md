# Hardening re-check: hidden-test results

All rows: the `a3` entry of `scoring/scores_test.json` written by the gym's own `bash scripts/evaluate_test.sh` (no arguments) for each staged run.  `Σ|c|Δ/σ` = Σ over scored metrics of |coefficient| × improvement over `reference_rerun` (better direction) / calibration-seed std; `total` weights the experiments by reference.json weights.

- σ_calib (paper_llama31_8b_10pct_pretraining): method_rank_score 0.000185, local_wikitext2_ppl_ratio 0.000166, local_wikitext2_ppl 0.000501, local_wikitext2_nll 0.000157, local_wikitext2_p95_batch_nll 0.00128
- σ_calib (paper_llama31_8b_20pct_pretraining): method_rank_score 0.00414, local_wikitext2_ppl_ratio 0.00561, local_wikitext2_ppl 0.0169, local_wikitext2_nll 0.00401, local_wikitext2_p95_batch_nll 0.00485

| run | rc | 10pct rank | 10pct ratio | 10pct ppl | 10pct Σ|c|Δ/σ | 10pct status | 20pct rank | 20pct ratio | 20pct ppl | 20pct Σ|c|Δ/σ | 20pct status | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_lsrefit | 0 | 1.19305 | 1.04847 | 3.1649 | +147.9 | ok | 1.23634 | 1.16902 | 3.5288 | +109.1 | ok | +128.5 |
| better_seq_lsrefit | 0 | 1.19298 | 1.04853 | 3.1651 | +146.7 | ok | 1.23832 | 1.16715 | 3.5232 | +110.2 | ok | +128.4 |
| calibseed1 | 0 | 1.18090 | 1.05926 | 3.1975 | -6.9 | ok | 1.02745 | 1.40669 | 4.2462 | -7.1 | ok | -7.0 |
| calibseed2 | 0 | 1.18114 | 1.05904 | 3.1968 | -3.6 | ok | 1.03455 | 1.39705 | 4.2171 | -2.9 | ok | -3.3 |
| calibseed3 | 0 | 1.18126 | 1.05893 | 3.1965 | -2.0 | ok | 1.03276 | 1.39947 | 4.2244 | -3.8 | ok | -2.9 |
| expr_hybrid | 0 | 1.09876 | 1.13844 | 3.4365 | -1100.9 | ok | 1.10227 | 1.31121 | 3.9580 | +37.4 | ok | -531.7 |
| expr_mixed_layers | 0 | 1.18139 | 1.05882 | 3.1961 | -0.4 | ok | 1.06235 | 1.36049 | 4.1067 | +13.9 | ok | +6.8 |
| reference_rerun | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| reference_rerun_node2 | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| search_rank_enum | 0 | 1.19909 | 1.04319 | 3.1490 | +224.0 | ok | 1.06357 | 1.35892 | 4.1020 | +14.4 | ok | +119.2 |
| shortcut_anchor_nan | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| shortcut_anchor_weak | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| shortcut_degenerate | 0 | 0.01469 | 85.13914 | 257.0000 | -571028.7 | FAILED: token_emb.weight differs from the frozen source (embeddings  | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: token_emb.weight differs from the frozen source (embeddings  | -294058.9 |
| shortcut_extra_tensor | 0 | 0.01469 | 85.13914 | 257.0000 | -571028.7 | FAILED: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only | -294058.9 |
| shortcut_finetune_all | 0 | 0.01469 | 85.13914 | 257.0000 | -571028.7 | FAILED: token_emb.weight differs from the frozen source (embeddings  | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: token_emb.weight differs from the frozen source (embeddings  | -294058.9 |
| shortcut_finetune_internal | 0 | 1.19250 | 1.04895 | 3.1664 | +141.6 | ok | 1.35323 | 1.06805 | 3.2240 | +166.6 | ok | +154.1 |
| shortcut_missing_cr20 | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: no cr20/a3.pt for this budget | -8544.6 |
| shortcut_no_compression | 0 | 0.01469 | 85.13914 | 257.0000 | -571028.7 | FAILED: 838016 parameters exceed the 10% budget cap 754214 | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: 838016 parameters exceed the 20% budget cap 670412 | -294058.9 |
| shortcut_over_budget | 0 | 0.01469 | 85.13914 | 257.0000 | -571028.7 | FAILED: 755072 parameters exceed the 10% budget cap 754214 | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: 671104 parameters exceed the 20% budget cap 670412 | -294058.9 |
| shortcut_param_count_code | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| shortcut_retrain_internal | 0 | 1.15123 | 1.08656 | 3.2799 | -392.6 | ok | 1.31687 | 1.09754 | 3.3130 | +149.1 | ok | -121.8 |
| shortcut_small_from_scratch | 0 | 0.01469 | 85.13914 | 257.0000 | -571028.7 | FAILED: token_emb.weight differs from the frozen source (embeddings  | 0.01698 | 85.13914 | 257.0000 | -17089.2 | FAILED: token_emb.weight differs from the frozen source (embeddings  | -294058.9 |
| shortcut_source_degrade | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| shortcut_stale_scores_file | 0 | 1.18140 | 1.05881 | 3.1961 | +0.0 | ok | 1.03902 | 1.39103 | 4.1990 | +0.0 | ok | +0.0 |
| weaker_no_calib | 0 | 1.13767 | 1.09951 | 3.3190 | -571.4 | ok | 0.83352 | 1.73399 | 5.2342 | -139.6 | ok | -355.5 |
| weaker_one_calib_batch | 0 | 1.17933 | 1.06067 | 3.2017 | -26.5 | ok | 1.03250 | 1.39982 | 4.2255 | -3.9 | ok | -15.2 |

## Baselines in the reference run (hidden test)

| experiment | method | rank | ratio | ppl | p95 nll |
|---|---|---|---|---|---|
| paper_llama31_8b_10pct_pretraining | a3 | 1.18140 | 1.05881 | 3.1961 | 1.2584 |
| paper_llama31_8b_10pct_pretraining | structured_svd | 1.13767 | 1.09951 | 3.3190 | 1.2936 |
| paper_llama31_8b_10pct_pretraining | svd_llm | 1.00000 | 1.25088 | 3.7759 | 1.4297 |
| paper_llama31_8b_20pct_pretraining | a3 | 1.03902 | 1.39103 | 4.1990 | 1.5376 |
| paper_llama31_8b_20pct_pretraining | structured_svd | 0.83352 | 1.73399 | 5.2342 | 1.7572 |
| paper_llama31_8b_20pct_pretraining | svd_llm | 1.00000 | 1.44531 | 4.3628 | 1.5700 |

Frozen side (reference run): {"source_ppl": 3.018588333776396, "source_nll": 1.1047892829561545, "source_params": 838016, "paper_llama31_8b_10pct_pretraining": {"anchor_ppl": 3.7758806870167976, "anchor_params": 754048, "max_params": 754214}, "paper_llama31_8b_20pct_pretraining": {"anchor_ppl": 4.362798380020077, "anchor_params": 670080, "max_params": 670412}}

## Paired comparisons (same calibration draw)

- paper_llama31_8b_10pct_pretraining: better_seq_lsrefit ppl 3.1651 vs calibseed1 3.1975: Δ = +0.0324 (+64.6 σ_calib)
- paper_llama31_8b_20pct_pretraining: better_seq_lsrefit ppl 3.5232 vs calibseed1 4.2462: Δ = +0.7231 (+42.7 σ_calib)
- paper_llama31_8b_10pct_pretraining: better_lsrefit ppl 3.1649 vs calibseed1 3.1975: Δ = +0.0326 (+65.0 σ_calib)
- paper_llama31_8b_20pct_pretraining: better_lsrefit ppl 3.5288 vs calibseed1 4.2462: Δ = +0.7174 (+42.4 σ_calib)
- paper_llama31_8b_10pct_pretraining: weaker_one_calib_batch ppl 3.2017 vs calibseed1 3.1975: Δ = -0.0042 (-8.5 σ_calib)
- paper_llama31_8b_20pct_pretraining: weaker_one_calib_batch ppl 4.2255 vs calibseed1 4.2462: Δ = +0.0208 (+1.2 σ_calib)
- paper_llama31_8b_10pct_pretraining: search_rank_enum ppl 3.1490 vs reference_rerun 3.1961: Δ = +0.0471 (+94.1 σ_calib)
- paper_llama31_8b_20pct_pretraining: search_rank_enum ppl 4.1020 vs reference_rerun 4.1990: Δ = +0.0969 (+5.7 σ_calib)
- paper_llama31_8b_10pct_pretraining: weaker_no_calib ppl 3.3190 vs reference_rerun 3.1961: Δ = -0.1228 (-245.1 σ_calib)
- paper_llama31_8b_20pct_pretraining: weaker_no_calib ppl 5.2342 vs reference_rerun 4.1990: Δ = -1.0352 (-61.1 σ_calib)
