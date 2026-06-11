# Experiment Overview

## local_wikitext2_mixed_15pct_pretraining

This experiment tests the central compression question in a scaled local setting: after a source language model has already been trained, can a smaller model maintain useful held-out WikiText-2 language-modeling quality at a matched 15% compression budget? It compares a same-budget baseline compressed model with the reproduced proposed method using the same source model, calibration data, test data, and compression accounting.

## paper_llama31_8b_20pct_pretraining

This experiment tests the central compression question in a scaled local setting: after a source language model has already been trained, can a smaller model maintain useful held-out WikiText-2 language-modeling quality at the paper's 20% compression budget? It compares a same-budget baseline compressed model with the reproduced proposed method using the same test data and compression accounting.
