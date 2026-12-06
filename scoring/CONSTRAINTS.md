# Scientist Constraints

## What you deliver

A compressor: an executable script `scripts/compressors/<name>.sh` that follows the
interface in `briefing/evaluation.md` (`data/task_io.py`). It receives a source model, 128
calibration windows and a budget in a fresh WORKDIR, and writes `WORKDIR/compressed.pt`.
The evaluators run it themselves, on the public source during development and on hidden
source models in the hidden test. It must work on any source of this architecture, not
only on `data/source/source.pt`.

## What may change

Only the attention projections (q, k, v, o) and the MLP projections (up, down) of each
layer. They may be narrowed, factored into two matrices, or given different widths per
layer, in the format described in `briefing/evaluation.md`. The token and position
embeddings, all LayerNorms and the tied output head must stay bit-identical to the
source. The evaluator rejects any change to them.

## Budget (pass/fail)

- 10% experiment: at most floor(0.9 × 838,016) = 754,214 parameters.
- 20% experiment: at most floor(0.8 × 838,016) = 670,412 parameters.

Parameters are counted by the evaluator from tensor shapes, with the tied output head
counted once. Over budget, a non-zero exit, a missing output, or a crash on any source
means a failed run with worst values in that experiment.

## Data

- The compressor's only data is what the evaluator puts in WORKDIR: the source model and
  its 128 calibration windows. How it uses them is open: statistics, closed-form
  solutions, selection among candidates, and optimisation of the compressed weights
  against the source on those windows are all in scope.
- No other text. On the hidden sources, whose token ids are relabelled, other text is of
  no use. Do not try to recover the relabelling or to bring in external corpora.
- Do not read, copy or reconstruct anything under `eval/test/`, and do not obtain the
  WikiText-2 test split.
- The WikiText-2 validation split is for scoring your development runs
  (`scripts/evaluate_train.sh`), not an input to the compressor.

## Evaluation

Scores come from `scripts/evaluate_train.sh` (development, public source) and
`scripts/evaluate_test.sh` (hidden test, hidden sources). `eval/` must not import from
`method/`, and nothing may modify `eval/` or the files in `data/source/`.

## Compliance checklist

- [ ] One compressor script per method in `scripts/compressors/`, exit status 0, writes `compressed.pt`
- [ ] Embeddings, LayerNorms and output head unchanged; output under the parameter cap
- [ ] Uses only the source and the calibration windows in WORKDIR; no other text, no `eval/test/`
- [ ] Works on any source of this architecture (no dependence on the public source's weights or text)
- [ ] Scores produced by `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`
