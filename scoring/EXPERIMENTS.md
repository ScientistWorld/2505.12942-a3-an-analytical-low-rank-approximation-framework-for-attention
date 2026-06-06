# Experiment Overview

## tiny_wikitext2_post_training_compression

This experiment tests the central compression question in a scaled local setting: after a source language model has already been trained, can a smaller model maintain useful held-out language-modeling quality under the same compression budget as a baseline? It compares the uncompressed source model, a baseline compressed model, and the reproduced proposed method using the same validation/test data and size accounting.
