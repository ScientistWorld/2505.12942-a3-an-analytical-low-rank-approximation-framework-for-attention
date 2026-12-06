# Evaluation Protocol

## What you submit: a compressor

A method is an executable script `scripts/compressors/<name>.sh`. Every script in that
folder is a method, and both evaluators run every one of them. The evaluators call it
once per (source model, budget), from the workspace root, as

    bash scripts/compressors/<name>.sh WORKDIR

`WORKDIR` is a fresh temporary folder holding:

- `source.pt`: `{"state_dict": {...}, "config": {...}}`, the uncompressed source model.
  `data.task_io.load_task(WORKDIR)` returns it as a `TinyTransformerLM`.
- `calibration.pt`: a LongTensor [128, 129] of token ids. These are text windows from
  the source's training distribution and the only data the compressor may use.
- `task.json`: `{"budget": 0.1 or 0.2, "max_params": ..., "source_params": ...,
  "n_calibration_windows": 128, "seq_len": 128}`.

The script must exit with status 0 after writing `WORKDIR/compressed.pt`. Use
`data.task_io.save_compressed`, or `torch.save` a `{"state_dict": {...}}` (or a plain
state_dict) that loads with `torch.load(..., weights_only=True)`. Only the tensors are
read; architecture and parameter count are inferred from tensor shapes. Anything else
the compressor writes is ignored.

Each call has a hang guard of 30 minutes, well above the shipped compressors' runtime of
under a minute per call on one GPU. A call that exceeds it counts as failed. No other
time limit exists, and time is not scored.

Rules the hidden test enforces:

- **Unseen sources.** The hidden source models are not in your data. Their token ids
  are relabelled by a hidden bijection, so text other than the calibration windows
  handed over in `WORKDIR` is of no use on them.
- **No access to the test side.** While compressors run, the hidden test's own folder
  is unreadable and its held-out text is not loaded.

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

An output fails if:

- the compressor exits non-zero or writes no `compressed.pt`;
- the file does not load, or has missing, extra or misshaped tensors;
- it has non-finite weights or a non-finite loss;
- it changes a frozen tensor;
- it exceeds the budget's parameter cap, floor((1 − budget) × source parameters).

A failure on any source model of an experiment gives that method the worst value in
every metric of the experiment. The worst value is that of a uniform byte distribution
(perplexity 257).

## Metrics (per experiment, per method)

All metrics are computed on every non-overlapping 128-byte window of the scoring text,
in full batches of 32 windows. On the hidden test they are averaged over the hidden
source models.

- `method_rank_score` (↑): perplexity of the fixed same-budget baseline model for that
  source, divided by your perplexity.
- `local_wikitext2_ppl_ratio` (↓): your perplexity divided by the uncompressed source's
  perplexity.
- `local_wikitext2_ppl` (↓): byte-level perplexity.
- `local_wikitext2_nll` (↓): mean next-byte negative log-likelihood (nats).
- `local_wikitext2_p95_batch_nll` (↓): 95th percentile of the per-batch mean NLL.

## Train vs test

- `bash scripts/evaluate_train.sh` runs every compressor on the public source with the
  public calibration windows. It scores the outputs on the public WikiText-2
  **validation** split and writes `scoring/scores_train.json`; the outputs are kept in
  `checkpoints/train/<name>/cr{10,20}.pt`. Use it for development. It checks
  `data/source/*.pt` against recorded hashes; do not modify those files.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test. It runs every
  compressor on the hidden source models with their calibration windows and scores the
  outputs on held-out WikiText-2 **test** text (relabelled like each source). The source
  models, comparison models, calibration windows and text all come from its own
  hash-checked copies. It writes `scoring/scores_test.json`, and only that file is
  ranked.

An honest compressor scores alike on both. A compressor that relies on anything specific
to the public source or its text does not carry over. Both evaluators are independent of
`method/`.
