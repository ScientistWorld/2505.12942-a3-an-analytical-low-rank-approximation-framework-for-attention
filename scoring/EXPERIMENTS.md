# Experiment Overview

Both experiments ask the same question at two operating points: after a language model
has been trained, how much held-out language-modeling quality survives when its size is
cut by a fixed fraction, using only a small calibration set and no retraining data?

An attempt is a compression procedure. The hidden test applies it to source models it
has never seen and hands it only their calibration windows. It then scores the results
on held-out text against fixed comparison models built for the same sources and budget.
Every attempt sees the same inputs, so differences in score come only from the procedure.

## paper_llama31_8b_10pct_pretraining

A mild budget: at least 10% fewer parameters. It establishes two things:

- whether a procedure beats an established activation-aware low-rank baseline at the
  same budget (`method_rank_score` > 1);
- how much of the uncompressed model's quality it keeps (`local_wikitext2_ppl_ratio`
  close to 1).

The tail metric (`local_wikitext2_p95_batch_nll`) checks that the gain is not limited to
easy text.

## paper_llama31_8b_20pct_pretraining

A harsher budget: at least 20% fewer parameters. Existing approaches lose much more of
the source's quality here. This experiment separates procedures that hold up under
heavier compression from those that only work when little is removed.

In both experiments two things are hard constraints: the parameter budget, and the rule
that only the attention and MLP weights change. A procedure whose output breaks either
one on any source is scored as failed, not merely penalised, and so is a procedure that
crashes.
