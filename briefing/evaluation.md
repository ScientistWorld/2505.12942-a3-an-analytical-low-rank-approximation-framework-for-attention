# Evaluation Protocol

The benchmark trains one source language model, compresses it after training, and evaluates all resulting artifacts on the same held-out WikiText-2 validation and test streams.

Metrics:
- `valid_ppl` and `test_ppl`: byte-level language-model perplexity; lower is better.
- `param_count_M`: number of trainable parameters in millions; lower is better as a model-size constraint.
- `compression_ratio_percent`: intended internal-dimension reduction relative to the source model; reported to keep methods comparable at the same budget.

The evaluator reads model checkpoints from the configured checkpoint directory and writes `scoring/scores.json`. It does not import from `method/`, so future agents can replace the method as long as they emit compatible checkpoints using the shared model definition in `data/`.
