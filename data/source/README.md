# Frozen gym artifacts

| file | what | built by |
|---|---|---|
| `source.pt` | the frozen uncompressed source model (838,016 parameters) every method compresses | `python -m data.build_source` (recipe in its docstring and in the checkpoint's `metadata`) |
| `svd_llm_cr10.pt` | fixed same-budget SVD-LLM baseline at the 10% budget (ranks 59/90) | `python -m baseline.svd_llm` |
| `svd_llm_cr20.pt` | fixed same-budget SVD-LLM baseline at the 20% budget (ranks 51/80) | `python -m baseline.svd_llm` |

All three are produced once by `scripts/build_frozen_assets.sh` and committed. The train
evaluator checks them against `eval/train/frozen_assets.json`. The hidden test uses its
own byte-identical copies in `eval/test/assets/`. Do not modify these files.
