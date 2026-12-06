# Research Direction

## Research Problem

Post-training compression of Transformer language models. Given a trained model and a
small calibration set (128 text windows), and nothing else, how should its internal
dimensions be reduced, or its weights re-represented, so that a fixed parameter budget
costs as little language-modeling quality as possible?

## Direction Scope

Improvements should stay within post-training, calibration-driven compression at the 10%
and 20% budgets, delivered as a compressor that works on any source model of this
architecture. The 20% budget is where existing approaches lose most of the source's
quality, so it has the most room. At 10% the remaining gap to the uncompressed source is
small, and gains there need care.

## Approach Scope

In bounds:
- better objectives or closed-form solutions for approximating the attention and MLP
  components;
- calibration statistics that account for errors accumulating across layers;
- optimal re-fitting of kept weights from calibration data;
- choosing between narrowing and factoring, and allocating widths and ranks across
  components and layers under the budget;
- better use of the calibration windows, including optimising the compressed weights
  against the source's outputs on them.

## Out of Bounds

- Any data other than the source model and calibration windows handed to the compressor
  (other corpora, the WikiText-2 train, validation or test text, recovering the hidden
  token relabelling).
- Changing the source model, its embeddings, its LayerNorms or its output head.
- Reading or modifying `eval/` or `data/source/`; changing the task or the evaluation
  protocol; making `eval/` depend on `method/`.
