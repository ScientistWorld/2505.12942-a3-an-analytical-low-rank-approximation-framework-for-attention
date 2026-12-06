# Research Direction

## Research Problem

Post-training compression of Transformer language models: given a trained model and a
small calibration set, how should its internal dimensions be reduced, or its weights
re-represented, so that a fixed parameter budget costs as little language-modeling
quality as possible, without retraining?

## Direction Scope

Improvements should stay within post-training, calibration-driven compression of the
fixed source model, at the 10% and 20% budgets. The 20% budget is where existing
approaches lose most of the source's quality, so it has the most room.

## Approach Scope

In bounds:
- better objectives or closed-form solutions for approximating the attention and MLP
  components;
- calibration statistics that account for errors accumulating across layers;
- optimal re-fitting of kept weights from calibration data (closed form);
- choosing between narrowing and factoring, and allocating widths and ranks across
  components and layers under the budget;
- better choice or use of calibration data from the train split.

## Out of Bounds

- Retraining, fine-tuning, distilling, or re-initialising and training any part of the
  model after compression.
- Changing the source model, its embeddings, its LayerNorms or its output head.
- Using validation text for anything but selection, or using test text or external
  corpora at all.
- Changing the task or the evaluation protocol; making `eval/` depend on `method/`.
