# Experiment Overview

Both experiments ask the same question at two operating points: after a language model
has been trained, how much held-out language-modeling quality survives when its size is
cut by a fixed fraction, with no retraining? Every attempt compresses the same frozen
source model. Every attempt is scored on the same held-out text against the same fixed
comparison models, so differences in score come only from the compression procedure.

## paper_llama31_8b_10pct_pretraining

A mild budget: at least 10% fewer parameters. It establishes whether a method beats an
established activation-aware low-rank baseline built at the same budget
(`method_rank_score` > 1), and how much of the uncompressed model's quality it keeps
(`local_wikitext2_ppl_ratio` close to 1). The tail metric
(`local_wikitext2_p95_batch_nll`) checks that the gain is not limited to easy text.

## paper_llama31_8b_20pct_pretraining

A harsher budget: at least 20% fewer parameters. Existing approaches lose much more of
the source's quality here, so this experiment separates methods that hold up under
heavier compression from those that only work when little is removed.

In both experiments the parameter budget is a hard constraint, as is the requirement
that only the attention and MLP weights change. A model that breaks either one is
scored as failed, not merely penalised.
