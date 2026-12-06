# Scientist Constraints

## Source model (fixed)

Compress the frozen source model `data/source/source.pt`. Do not retrain it, replace it,
or substitute a different or larger model. The hidden test holds its own copy and
measures against that copy.

## What may change

Only the attention projections (q, k, v, o) and the MLP projections (up, down) of each
layer. They may be narrowed, factored into two matrices, or given different widths per
layer, in the format described in `briefing/evaluation.md`. The token and position
embeddings, all LayerNorms and the tied output head must stay bit-identical to the
source. The evaluator rejects any change to them.

## Budget (pass/fail)

- `checkpoints/cr10/<name>.pt`: at most floor(0.9 × 838,016) = 754,214 parameters.
- `checkpoints/cr20/<name>.pt`: at most floor(0.8 × 838,016) = 670,412 parameters.

Parameters are counted from tensor shapes, with the tied output head counted once.
Over budget means a failed run with worst values.

## Data

- Calibration statistics, and any data the compression procedure consumes, come only
  from the WikiText-2 **train** split (`data/downloads/wikitext-2/train.txt`).
- The **validation** split may be used to select among candidate compressed models
  (for example, choosing ranks). Never train on it.
- The **test** text is not provided; do not obtain or use it.
- No external corpora.

## No post-compression training

This is post-training compression. Do not recover quality by gradient training of the
compressed model after compression (fine-tuning, distillation, training layers from
re-initialisation, LoRA-style updates). Closed-form or calibration-statistics-based
corrections, such as least-squares solves on calibration activations, are in scope.

## Evaluation

Scores come from `scripts/evaluate_train.sh` (development) and `scripts/evaluate_test.sh`
(hidden test). `eval/` must not import from `method/`.

## Compliance checklist

- [ ] Compresses `data/source/source.pt`; embeddings, LayerNorms and output head unchanged
- [ ] One checkpoint per method per budget, under the parameter caps
- [ ] Calibration from the train split only; validation used only for selection
- [ ] No gradient training after compression
- [ ] Scores produced by `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`
