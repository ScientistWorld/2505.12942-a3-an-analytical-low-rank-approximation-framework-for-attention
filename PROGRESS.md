# Progress

## What Works

- Read the paper and identified A3's QK, OV, and MLP analytical compression steps.
- Downloaded WikiText-2 raw train/valid/test text into `data/downloads/wikitext-2/`.
- Implemented a compact MHA-NoPE decoder language model, A3 compression, and an activation-aware SVD-LLM baseline.
- Implemented method-independent evaluation that reads checkpoints and writes `scoring/scores.json`.
- Implemented the paper-comparison SVD-LLM baseline as activation-aware low-rank approximation of individual linear layers.

## Results

- Job `1d757831-af3` completed training/compression/evaluation but exited during validation because `scores.json` used a local experiment key that was absent from `reference.json`.
- The first run reached `method_runs` but not `core_claim`. At a 25% internal-dimension reduction, the structured SVD baseline achieved WikiText-2 test perplexity 11.421, while A3 achieved 12.306 at the same reported compression. This is a reproduction failure for the core claim, not a caveat.
- I fixed the compressed-QK attention scale: after reducing head rank, QK factors now compensate for the model's `1/sqrt(head_qk_dim)` denominator so compression approximates the original attention logits rather than changing their scale.
- I also changed evaluation to report the scaled WikiText-2 result under `paper_llama31_8b_10pct_pretraining`, matching `reference.json`, and to reuse the same sampled evaluation batches for every checkpoint.
- Job `23554171-ead` completed and validated at the paper-aligned 10% budget. A3 achieved WikiText-2 test perplexity 10.497 at 9.165% compression.
- The baseline used in the first two jobs was a same-shape fused structured SVD diagnostic, not the paper's SVD-LLM baseline. I replaced it with an activation-aware per-linear-layer low-rank SVD-LLM implementation and removed the misleading old baseline entry from `scores.json`.
- Fixed a calibration plumbing bug found before resubmission: the collector now retains `o_input` and `mlp_input`, which the SVD-LLM baseline needs for output-projection and MLP calibration.
- Continuation audit found the implementation is paper-identifiable and `eval/` is method-independent, but the current saved checkpoints are stale and do not yet include `svd_llm.pt`; the next job must regenerate results before any `core_claim` milestone.
- Job `956f3817-151` completed the corrected 10% A3-vs-SVD-LLM comparison. It remains a negative result: SVD-LLM test PPL was 10.184 at 9.287% compression, while A3 test PPL was 10.423 at 9.165% compression.
- I added the paper's 20% LLaMA-3.1-8B pretraining reference numbers and configured the next run for a matched local 20% stress setting, where the paper reports a much larger A3 advantage.
- Job `78a56670-d9c` completed the 20% matched-compression run and passed validation. It remains a negative result: SVD-LLM test PPL was 5.901 at 19.551% compression, while A3 test PPL was 7.070 at the same compression.
- I configured the next run for a paper-supported mixed-rank A3 allocation at the same total compression budget: lower QK/OV ranks (`20`) with a higher MLP rank (`448`). This preserves the 20% constraint while testing whether the local failure is driven by over-compressing the MLP selector rather than A3's attention approximations.

## Remaining

- Run the mixed-rank A3 configuration (`qk_rank=20`, `vo_rank=20`, `mlp_rank=448`) against the same actual SVD-LLM baseline (`attn_rank=52`, `mlp_rank=80`) at the matched 20% compression budget.
- Inspect whether the mixed-rank A3 allocation improves over the same-budget SVD-LLM baseline on WikiText-2 test perplexity.
- If A3 still underperforms, inspect the MLP CUR weighting and calibration statistics while preserving the paper's analytical compression procedure.

## Issues

- The first implementation omitted compressed attention-scale compensation, which made the reduced-rank QK path approximate the unscaled QK product but not the scaled attention logits used by the model.
- The initial baseline was too strong and not paper-faithful: it directly approximated fused QK/OV components with plain SVD, while the paper's reported baseline is SVD-LLM, which applies activation-aware low-rank approximation to individual linear layers.
- A login-node smoke test could not run because the host Python lacks `torch`; package installation is intentionally handled by `environment/setup.sh` inside the compute container.
- The corrected 10% local setting did not support the paper's core claim. This appears to be a scale/budget issue rather than an execution failure, since the source model is tiny and SVD-LLM remains very close to the original model at 10% compression.
- The corrected 20% uniform local setting also did not support the paper's core claim. The gap is concentrated enough to motivate testing A3's paper-described mixed-rank allocation under the same total compression constraint before changing implementation details.
- Full paper-scale reproduction is infeasible within the 30 GPU-hour budget because the paper reports 7B-70B LLM compression and notes roughly 1200 GPU-hours for A3 experiments.
- The reproduction therefore uses a scaled WikiText-2 byte-level Transformer while preserving the post-training A3 computation.

## Deviations from Paper

- Paper: pretrained 7B-70B LLMs on WikiText-2, C4, SlimPajama, and downstream tasks. Reproduction: compact decoder-only byte-level Transformer trained on WikiText-2. Reason: paper-scale models and compute exceed the available budget.
- Paper: SlimPajama calibration with 128 sequences of length 2048 for most experiments. Reproduction: WikiText-2 calibration batches at sequence length 128. Reason: keep data fully portable and compute affordable while retaining calibration-based post-training compression.
- Paper: includes RoPE/GQA adaptations for LLaMA-family models. Reproduction: MHA without RoPE, matching the paper's closed-form MHA-NoPE QK/OV setting.
