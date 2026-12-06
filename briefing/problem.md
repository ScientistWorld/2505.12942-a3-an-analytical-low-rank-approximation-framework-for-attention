# Problem Definition

The problem is **post-training compression** of an autoregressive Transformer language
model. A compressor is given one trained decoder-only model (the *source*) and a small
set of unlabeled calibration text windows. It must produce a smaller model that keeps as
much of the source's language-modeling quality as possible, under a hard parameter
budget. It has no other data and does not retrain the source.

A solution is therefore a **procedure**, not a fixed set of weights. It is a compressor
program that the evaluators run on each source model they hold (interface in
`briefing/evaluation.md` and `data/task_io.py`):

- **Development:** the public source `data/source/source.pt` with the public calibration
  windows `data/source/calibration.pt`, scored on the WikiText-2 validation split.
- **Hidden test:** two hidden source models the compressor has never seen. They use the
  same architecture and the same training recipe, with their own seeds. They were
  trained on the same kind of text, but with the byte ids relabelled by a fixed hidden
  bijection. Each comes with its own 128 calibration windows, and each is scored on
  held-out text.

Every source is a byte-level 4-layer multi-head-attention decoder: learned absolute
position embeddings and no rotary encoding, d_model 128, 4 heads of width 32, a ReLU MLP
of width 512, vocabulary 257, context 128 bytes, 838,016 parameters. Each is trained to
convergence (30,000 steps, about 23 epochs of WikiText-2 train). This is far smaller
than the 7–70B models of the original study, but the compression question is the same.

The calibration set is 128 windows of 129 tokens (128 inputs and the next token): the
same number of sequences as the original study's calibration set, at this model's full
context length. Each window is drawn from the source's training distribution. It is the
only data a compressor may use. A compressor may use it in any way, for statistics,
closed-form solutions, selection among candidates, or optimisation.

Two operating points are scored:

| experiment | budget | parameter cap |
|---|---|---|
| `paper_llama31_8b_10pct_pretraining` | at least 10% fewer parameters | ≤ 754,214 |
| `paper_llama31_8b_20pct_pretraining` | at least 20% fewer parameters | ≤ 670,412 |

A compressed model may change only the attention projections (query, key, value, output)
and the MLP projections of every layer. They may become narrower (fewer dimensions per
head or fewer MLP channels), be factored into two thinner matrices, or take different
widths in different layers (see `briefing/evaluation.md` for the exact format). The
token and position embeddings, every LayerNorm, and the tied output head must stay
exactly the source's.

Quality is the byte-level perplexity of the compressed model on held-out text. Each
experiment also has a fixed, same-budget comparison model for every source, made by an
established activation-aware low-rank baseline. For the public source these are
`data/source/svd_llm_cr10.pt` and `data/source/svd_llm_cr20.pt`.
