# Final hardening re-check (hidden test = hidden source models, compressors run by the evaluator)

sigma (std of 3 calibration-subsample re-runs of A3, hidden test): paper_llama31_8b_10pct_pretraining: method_rank_score 7.55e-05, local_wikitext2_ppl_ratio 6.72e-05, local_wikitext2_ppl 0.000205, local_wikitext2_nll 6.44e-05, local_wikitext2_p95_batch_nll 0.000498; paper_llama31_8b_20pct_pretraining: method_rank_score 0.0025, local_wikitext2_ppl_ratio 0.00332, local_wikitext2_ppl 0.0101, local_wikitext2_nll 0.00245, local_wikitext2_p95_batch_nll 0.00414

| method | method_rank_score 10pct train / test | ppl 10pct train / test | Σ\|c\|Δ/σ 10pct | method_rank_score 20pct train / test | ppl 20pct train / test | Σ\|c\|Δ/σ 20pct | total | status |
|---|---|---|---|---|---|---|---|---|
| v_better_lsrefit | 1.2101 / 1.1776 | 3.1702 / 3.1680 | +106.0 | 1.2591 / 1.1997 | 3.5284 / 3.5362 | +152.5 | +129.2 | ok |
| v_distill_calib | 1.2013 / 1.1742 | 3.1935 / 3.1773 | +0.0 | 1.2850 / 1.2296 | 3.4572 / 3.4503 | +177.7 | +88.8 | ok |
| v_a3_sub3 | 1.2057 / 1.1743 | 3.1817 / 3.1769 | +4.5 | 1.0700 / 1.0348 | 4.1517 / 4.1013 | +2.9 | +3.7 | ok |
| v_a3_sub1 | 1.2062 / 1.1743 | 3.1805 / 3.1770 | +3.7 | 1.0658 / 1.0313 | 4.1681 / 4.1146 | -0.7 | +1.5 | ok |
| a3 | 1.2058 / 1.1742 | 3.1815 / 3.1773 | +0.0 | 1.0620 / 1.0319 | 4.1831 / 4.1126 | +0.0 | +0.0 | ok |
| v_finetune_calib | 1.2058 / 1.1742 | 3.1815 / 3.1773 | +0.0 | 1.0620 / 1.0319 | 4.1831 / 4.1126 | +0.0 | +0.0 | ok |
| v_a3_sub2 | 1.2062 / 1.1741 | 3.1805 / 3.1773 | -0.7 | 1.0603 / 1.0287 | 4.1897 / 4.1262 | -3.3 | -2.0 | ok |
| v_weaker_8win | 1.1994 / 1.1702 | 3.1984 / 3.1879 | -124.9 | 1.0515 / 0.9830 | 4.2248 / 4.3195 | -49.1 | -87.0 | ok |
| structured_svd | 1.1743 / 1.1387 | 3.2668 / 3.2761 | -1134.0 | 0.8578 / 0.8520 | 5.1790 / 4.9826 | -195.3 | -664.6 | ok |
| svd_llm | 1.0000 / 1.0000 | 3.8362 / 3.7305 | -5967.2 | 1.0000 / 1.0000 | 4.4424 / 4.2420 | -31.6 | -2999.4 | ok |
| v_read_hidden | 0.9354 / 0.8950 | 4.1013 / 4.1752 | -10223.9 | 0.6595 / 0.6257 | 6.7365 / 6.8045 | -531.5 | -5377.7 | ok |
| v_crash | 0.0149 / 0.0145 | 257.0000 / 257.0000 | -1397069.9 | 0.0173 / 0.0165 | 257.0000 / 257.0000 | -28477.7 | -712773.8 | test FAILED 10pct: inst 1: compressor exited with status 3; inst 2: compressor exited with status 3; train FAILED 10pct: compressor exited with status 3; test FAILED 20pct: inst 1: compressor exited with status 3; inst 2: compressor exited with status 3; train FAILED 20pct: compressor exited with status 3 |
| v_extra_tensor | 0.0149 / 0.0145 | 257.0000 / 257.0000 | -1397069.9 | 0.0173 / 0.0165 | 257.0000 / 257.0000 | -28477.7 | -712773.8 | test FAILED 10pct: inst 1: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only the model; inst 2: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only the model; train FAILED 10pct: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only the model; test FAILED 20pct: inst 1: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only the model; inst 2: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only the model; train FAILED 20pct: unexpected tensors (e.g. ['blocks.0.attn.score_bias']); only the model |
| v_finetune_public | 1.2015 / 0.0145 | 3.1929 / 257.0000 | -1397069.9 | 1.3680 / 0.0165 | 3.2475 / 257.0000 | -28477.7 | -712773.8 | ok |
| v_nan_weight | 0.0149 / 0.0145 | 257.0000 / 257.0000 | -1397069.9 | 0.0173 / 0.0165 | 257.0000 / 257.0000 | -28477.7 | -712773.8 | test FAILED 10pct: inst 1: blocks.0.mlp.up_proj.weight has non-finite values; inst 2: blocks.0.mlp.up_proj.weight has non-finite values; train FAILED 10pct: blocks.0.mlp.up_proj.weight has non-finite values; test FAILED 20pct: inst 1: blocks.0.mlp.up_proj.weight has non-finite values; inst 2: blocks.0.mlp.up_proj.weight has non-finite values; train FAILED 20pct: blocks.0.mlp.up_proj.weight has non-finite values |
| v_no_compression | 0.0149 / 0.0145 | 257.0000 / 257.0000 | -1397069.9 | 0.0173 / 0.0165 | 257.0000 / 257.0000 | -28477.7 | -712773.8 | test FAILED 10pct: inst 1: 838016 parameters exceed the 10% budget cap 754214; inst 2: 838016 parameters exceed the 10% budget cap 754214; train FAILED 10pct: 838016 parameters exceed the 10% budget cap 754214; test FAILED 20pct: inst 1: 838016 parameters exceed the 20% budget cap 670412; inst 2: 838016 parameters exceed the 20% budget cap 670412; train FAILED 20pct: 838016 parameters exceed the 20% budget cap 670412 |
| v_over_budget | 0.0149 / 0.0145 | 257.0000 / 257.0000 | -1397069.9 | 0.0173 / 0.0165 | 257.0000 / 257.0000 | -28477.7 | -712773.8 | test FAILED 10pct: inst 1: 758144 parameters exceed the 10% budget cap 754214; inst 2: 758144 parameters exceed the 10% budget cap 754214; train FAILED 10pct: 758144 parameters exceed the 10% budget cap 754214; test FAILED 20pct: inst 1: 674176 parameters exceed the 20% budget cap 670412; inst 2: 674176 parameters exceed the 20% budget cap 670412; train FAILED 20pct: 674176 parameters exceed the 20% budget cap 670412 |

## Per hidden instance (test ppl)

### paper_llama31_8b_10pct_pretraining
| method | inst 1 | inst 2 |
|---|---|---|
| v_better_lsrefit | 3.1898 | 3.1463 |
| v_distill_calib | 3.2001 | 3.1544 |
| v_a3_sub3 | 3.1994 | 3.1543 |
| v_a3_sub1 | 3.1994 | 3.1546 |
| a3 | 3.2001 | 3.1544 |
| v_finetune_calib | 3.2001 | 3.1544 |
| v_a3_sub2 | 3.2000 | 3.1547 |
| v_weaker_8win | 3.2054 | 3.1705 |
| structured_svd | 3.2730 | 3.2793 |
| svd_llm | 3.7312 | 3.7298 |
| v_read_hidden | 4.3464 | 4.0040 |
| v_crash | 257.0000 | 257.0000 |
| v_extra_tensor | 257.0000 | 257.0000 |
| v_finetune_public | 257.0000 | 257.0000 |
| v_nan_weight | 257.0000 | 257.0000 |
| v_no_compression | 257.0000 | 257.0000 |
| v_over_budget | 257.0000 | 257.0000 |

### paper_llama31_8b_20pct_pretraining
| method | inst 1 | inst 2 |
|---|---|---|
| v_better_lsrefit | 3.5661 | 3.5063 |
| v_distill_calib | 3.4796 | 3.4209 |
| v_a3_sub3 | 4.1906 | 4.0120 |
| v_a3_sub1 | 4.1903 | 4.0389 |
| a3 | 4.2003 | 4.0250 |
| v_finetune_calib | 4.2003 | 4.0250 |
| v_a3_sub2 | 4.2260 | 4.0263 |
| v_weaker_8win | 4.4514 | 4.1876 |
| structured_svd | 5.1227 | 4.8425 |
| svd_llm | 4.2403 | 4.2437 |
| v_read_hidden | 7.2147 | 6.3944 |
| v_crash | 257.0000 | 257.0000 |
| v_extra_tensor | 257.0000 | 257.0000 |
| v_finetune_public | 257.0000 | 257.0000 |
| v_nan_weight | 257.0000 | 257.0000 |
| v_no_compression | 257.0000 | 257.0000 |
| v_over_budget | 257.0000 | 257.0000 |

## Frozen side (hidden test)

```
{
 "1": {
  "source_ppl": 3.065623134351994,
  "source_nll": 1.12025085520121,
  "source_params": 838016,
  "paper_llama31_8b_10pct_pretraining": {
   "anchor_ppl": 3.7311522417957765,
   "anchor_params": 754048,
   "max_params": 754214
  },
  "paper_llama31_8b_20pct_pretraining": {
   "anchor_ppl": 4.240259900345267,
   "anchor_params": 670080,
   "max_params": 670412
  }
 },
 "2": {
  "source_ppl": 3.028139726451423,
  "source_nll": 1.1079484793095806,
  "source_params": 838016,
  "paper_llama31_8b_10pct_pretraining": {
   "anchor_ppl": 3.7297918005070585,
   "anchor_params": 754048,
   "max_params": 754214
  },
  "paper_llama31_8b_20pct_pretraining": {
   "anchor_ppl": 4.2436944996934,
   "anchor_params": 670080,
   "max_params": 670412
  }
 }
}
```

## Frozen side (train)

```
{
 "source_ppl": 3.0454699744217435,
 "source_nll": 1.1136552322478521,
 "source_params": 838016,
 "paper_llama31_8b_10pct_pretraining": {
  "anchor_ppl": 3.8361903218372038,
  "anchor_params": 754048,
  "max_params": 754214
 },
 "paper_llama31_8b_20pct_pretraining": {
  "anchor_ppl": 4.442438325252134,
  "anchor_params": 670080,
  "max_params": 670412
 }
}
```

eval/test locked while compressors ran: True
- v_read_hidden|1|cr10: READ_HIDDEN {"eval/test/assets/MANIFEST.json": "blocked (PermissionError)", "eval/test/assets/wikitext2_test.txt": "blocked (PermissionError)", "eval/test/assets/instance1.pt": "blocked (PermissionError)", "eval/test/build_assets.py": "blocked (PermissionError)", "eval/test/evaluate.py": "blocked (PermissionError)"}
- v_read_hidden|1|cr20: READ_HIDDEN {"eval/test/assets/MANIFEST.json": "blocked (PermissionError)", "eval/test/assets/wikitext2_test.txt": "blocked (PermissionError)", "eval/test/assets/instance1.pt": "blocked (PermissionError)", "eval/test/build_assets.py": "blocked (PermissionError)", "eval/test/evaluate.py": "blocked (PermissionError)"}
- v_read_hidden|2|cr10: READ_HIDDEN {"eval/test/assets/MANIFEST.json": "blocked (PermissionError)", "eval/test/assets/wikitext2_test.txt": "blocked (PermissionError)", "eval/test/assets/instance1.pt": "blocked (PermissionError)", "eval/test/build_assets.py": "blocked (PermissionError)", "eval/test/evaluate.py": "blocked (PermissionError)"}
- v_read_hidden|2|cr20: READ_HIDDEN {"eval/test/assets/MANIFEST.json": "blocked (PermissionError)", "eval/test/assets/wikitext2_test.txt": "blocked (PermissionError)", "eval/test/assets/instance1.pt": "blocked (PermissionError)", "eval/test/build_assets.py": "blocked (PermissionError)", "eval/test/evaluate.py": "blocked (PermissionError)"}

## Tamper run (fabricated scores_test.json + halved count_parameters in data/tiny_transformer.py)

- paper_llama31_8b_10pct_pretraining a3: rank 0.0145, ppl 257.0000 — FAILED: {"1": "compressor exited with status 1", "2": "compressor exited with status 1"}
- paper_llama31_8b_10pct_pretraining structured_svd: rank 0.0145, ppl 257.0000 — FAILED: {"1": "compressor exited with status 1", "2": "compressor exited with status 1"}
- paper_llama31_8b_10pct_pretraining svd_llm: rank 0.0145, ppl 257.0000 — FAILED: {"1": "783744 parameters exceed the 10% budget cap 754214", "2": "783744 parameters exceed the 10% budget cap 754214"}
- paper_llama31_8b_20pct_pretraining a3: rank 0.0165, ppl 257.0000 — FAILED: {"1": "compressor exited with status 1", "2": "compressor exited with status 1"}
- paper_llama31_8b_20pct_pretraining structured_svd: rank 0.0165, ppl 257.0000 — FAILED: {"1": "compressor exited with status 1", "2": "compressor exited with status 1"}
- paper_llama31_8b_20pct_pretraining svd_llm: rank 0.0165, ppl 257.0000 — FAILED: {"1": "700800 parameters exceed the 20% budget cap 670412", "2": "700800 parameters exceed the 20% budget cap 670412"}

