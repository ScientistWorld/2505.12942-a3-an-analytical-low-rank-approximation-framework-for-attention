# Progress

## What Works

- Read the paper and identified A3's QK, OV, and MLP analytical compression steps.
- Downloaded WikiText-2 raw train/valid/test text into `data/downloads/wikitext-2/`.
- Implemented a compact MHA-NoPE decoder language model, A3 compression, and a same-shape structured SVD baseline.
- Implemented method-independent evaluation that reads checkpoints and writes `scoring/scores.json`.

## Results

No compute job has completed yet. The next submitted job trains the compact source model, applies A3 and the baseline, evaluates perplexity and size metrics, then runs `validate.py --compare`.

## Remaining

- Run the first offline compute job.
- Inspect `scoring/scores.json` and decide whether results support the core claim.
- If the method underperforms the baseline, tune training length, calibration batches, or compression rank while preserving the algorithm.

## Issues

- Full paper-scale reproduction is infeasible within the 30 GPU-hour budget because the paper reports 7B-70B LLM compression and notes roughly 1200 GPU-hours for A3 experiments.
- The reproduction therefore uses a scaled WikiText-2 byte-level Transformer while preserving the post-training A3 computation.

## Deviations from Paper

- Paper: pretrained 7B-70B LLMs on WikiText-2, C4, SlimPajama, and downstream tasks. Reproduction: compact decoder-only byte-level Transformer trained on WikiText-2. Reason: paper-scale models and compute exceed the available budget.
- Paper: SlimPajama calibration with 128 sequences of length 2048 for most experiments. Reproduction: WikiText-2 calibration batches at sequence length 128. Reason: keep data fully portable and compute affordable while retaining calibration-based post-training compression.
- Paper: includes RoPE/GQA adaptations for LLaMA-family models. Reproduction: MHA without RoPE, matching the paper's closed-form MHA-NoPE QK/OV setting.
