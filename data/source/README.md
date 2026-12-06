# Public development instance (gym-owned; do not modify)

| file | what | built by |
|---|---|---|
| `source.pt` | the frozen uncompressed public source model (838,016 parameters) | `python -m data.build_source` (recipe in its docstring and in the checkpoint's `metadata`) |
| `calibration.pt` | its calibration windows: LongTensor [128, 129], WikiText-2 train, seed 0 | `data.task_io.make_calibration_windows` |
| `svd_llm_cr10.pt` | fixed same-budget SVD-LLM comparison model at 10% (ranks 59/90) | `python -m baseline.svd_llm` |
| `svd_llm_cr20.pt` | fixed same-budget SVD-LLM comparison model at 20% (ranks 51/80) | `python -m baseline.svd_llm` |

All four are built once by `scripts/build_frozen_assets.sh` and committed.
`scripts/evaluate_train.sh` hands `source.pt` and `calibration.pt` to every compressor
and checks all four against `eval/train/frozen_assets.json`. The hidden test does not
use them: it holds its own hidden source models, calibration windows and comparison
models.
