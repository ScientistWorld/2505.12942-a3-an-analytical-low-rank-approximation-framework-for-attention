# Experiment Overview

## paper_llama31_8b_20pct_pretraining

This experiment tests the central compression question in a scaled local setting: after a source language model has already been trained, can a smaller model maintain useful held-out WikiText-2 language-modeling quality at the paper's 20% compression budget? It compares a same-budget baseline compressed model with the reproduced proposed method using the same test data and compression accounting.

The current local reproduction uses a compact WikiText-2 byte-level source model instead of the paper-scale LLaMA model. When the exact 20% compression point is unstable for this compact model, supplementary same-budget rank-allocation searches may report a nearby compression ratio under this experiment key while keeping `compression_ratio_percent` explicit.
