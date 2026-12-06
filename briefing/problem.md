# Problem Definition

The problem is **post-training compression** of an autoregressive Transformer language
model. You are given one trained decoder-only model (the *source*) and a small unlabeled
calibration set. Produce a smaller model that keeps as much of the source's
language-modeling quality as possible, under a hard parameter budget, **without
retraining it**.

The source is fixed and shared by everyone: `data/source/source.pt`, a byte-level
4-layer multi-head-attention decoder without positional rotation (learned absolute
position embeddings, d_model 128, 4 heads of width 32, ReLU MLP of width 512, vocabulary
257, context 128 bytes, 838,016 parameters), trained to convergence on the WikiText-2
train split. It is far smaller than the 7–70B models of the original study, but the
compression question is the same.

Two operating points are scored:

| experiment | budget | parameter cap |
|---|---|---|
| `paper_llama31_8b_10pct_pretraining` | at least 10% fewer parameters | ≤ 754,214 |
| `paper_llama31_8b_20pct_pretraining` | at least 20% fewer parameters | ≤ 670,412 |

What a compressed model may change: the attention projections (query, key, value,
output) and the MLP projections of every layer. They may become narrower (fewer
dimensions per head or fewer MLP channels), be factored into two thinner matrices, or
take different widths in different layers (see `briefing/evaluation.md` for the exact
format). The token and position embeddings, every LayerNorm, and the tied output head
must stay exactly the source's.

Quality is the byte-level perplexity of the compressed model on held-out WikiText-2 text.
For reference, the gym also ships a fixed, same-budget compressed model for each budget,
made by an established activation-aware low-rank baseline: `data/source/svd_llm_cr10.pt`
and `data/source/svd_llm_cr20.pt`.
