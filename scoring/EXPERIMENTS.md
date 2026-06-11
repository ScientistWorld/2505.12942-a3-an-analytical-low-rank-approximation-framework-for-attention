# Experiment Overview

## paper_llama31_8b_10pct_pretraining

This experiment tests the central compression question in a scaled local setting: after a source language model has already been trained, can a smaller model maintain useful held-out WikiText-2 language-modeling quality at the paper's 10% compression budget? It compares a same-budget baseline compressed model with the reproduced proposed method using the same source model, calibration data, test data, and compression accounting.

The local reproduction uses a compact WikiText-2 byte-level source model instead of the paper-scale LLaMA model. The scored language-modeling metric is therefore normalized as compressed-model test perplexity divided by the uncompressed source-model test perplexity; raw local perplexities are diagnostic only. The 10% setting is the current core target because it preserves a non-trivial but less destructive compression constraint for this scaled model.

## paper_llama31_8b_20pct_pretraining

This stress experiment uses the same comparison structure at the paper's 20% compression budget. Earlier scaled runs showed A3 improving over its own uniform allocation but not over SVD-LLM, so it remains useful for future agents but is not the active minimum target.
