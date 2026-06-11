# Experiment Overview

## paper_llama31_8b_10pct_pretraining

This experiment tests the central compression question in a scaled local setting: after a source language model has already been trained, can a smaller model maintain useful held-out WikiText-2 language-modeling quality at the paper's 10% compression budget? It compares same-budget compressed checkpoints using the same source model, calibration data, test data, and compression accounting.

The local reproduction uses a compact WikiText-2 byte-level source model instead of the paper-scale LLaMA model. Absolute perplexity is therefore reported only as a local metric, while the paper-comparable primary metric records which method has lower measured PPL at the fixed compression budget. The 10% setting is the current core target because it preserves a non-trivial but less destructive compression constraint for this scaled model.
