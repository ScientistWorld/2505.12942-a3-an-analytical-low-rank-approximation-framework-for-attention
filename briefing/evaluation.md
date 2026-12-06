# Evaluation Protocol

## What you submit

For each budget, one checkpoint per method name:

    checkpoints/cr10/<name>.pt     (10% budget)
    checkpoints/cr20/<name>.pt     (20% budget)

Every `<name>` found in either folder is scored in **both** experiments. A name with no
checkpoint for one budget gets the worst value in every metric of that experiment.

A checkpoint is a `torch.save` of `{"state_dict": {...}}` (or a plain state_dict), and it
must load with `torch.load(..., weights_only=True)`: tensors, plus plain Python
containers and numbers in any extra entries. Only the tensors in `state_dict` are read.
The architecture and parameter count are inferred from tensor shapes. Any `config` or
`metadata` you store is ignored.

The state_dict must contain exactly these tensors (l = 0..3), all finite:

- `token_emb.weight` [257,128], `pos_emb.weight` [128,128], `ln_f.{weight,bias}`, and
  `blocks.l.ln1.{weight,bias}`, `blocks.l.ln2.{weight,bias}`. These must be
  bit-identical to the source's. `lm_head.weight` is optional; if present, it must equal
  `token_emb.weight`.
- For each of `blocks.l.attn.{q,k,v,o}_proj` and `blocks.l.mlp.{up,down}_proj`: either
  `<proj>.weight` with shape [out, in], or a factored pair `<proj>.down.weight` [r, in]
  plus `<proj>.up.weight` [out, r].
- The q and k outputs have the same width, 4·qk_l. The v output and o input have width
  4·vo_l. The up output and down input have width mlp_l. Inputs and outputs that touch
  the residual stream have width 128. Widths may differ between layers.

The forward pass is the source's: pre-LN residual blocks, causal softmax attention with
scores divided by sqrt(qk_l), ReLU MLP, and the output head tied to the token embedding.
`data/tiny_transformer.py` (`TinyTransformerLM` and `LowRankTinyTransformerLM`) writes
compatible state_dicts for the uniform-width cases.

## Gates (pass/fail)

A checkpoint fails if it does not load, has missing, extra or misshaped tensors, has
non-finite weights or a non-finite loss, changes a frozen tensor, or exceeds the budget's
parameter cap. A failed checkpoint gets the worst value in every metric: that of a
uniform byte distribution (perplexity 257).

## Metrics (per experiment, per method)

All metrics are computed on every non-overlapping 128-byte window of the text, in full
batches of 32 windows.

- `method_rank_score` (↑): perplexity of the gym's fixed same-budget baseline model,
  divided by your perplexity.
- `local_wikitext2_ppl_ratio` (↓): your perplexity divided by the frozen source's
  perplexity.
- `local_wikitext2_ppl` (↓): byte-level perplexity.
- `local_wikitext2_nll` (↓): mean next-byte negative log-likelihood (nats).
- `local_wikitext2_p95_batch_nll` (↓): 95th percentile of the per-batch mean NLL.

## Train vs test

- `bash scripts/evaluate_train.sh` scores everything on the public WikiText-2
  **validation** split and writes `scoring/scores_train.json`. Use it for development.
  It checks `data/source/*.pt` against recorded hashes; do not modify those files.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test. It uses the same
  protocol on held-out WikiText-2 **test** text that is not part of your data. The
  source model, the baseline models and the text all come from its own hash-checked
  copies, and it writes `scoring/scores_test.json`. Only that file is ranked.

Both evaluators are independent of `method/`.
