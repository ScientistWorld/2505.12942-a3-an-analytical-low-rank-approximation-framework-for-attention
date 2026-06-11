# Research Direction

## Research Problem

This benchmark studies post-training compression for Transformer language models. The question is how to reduce model size after training while preserving language-modeling quality.

## Direction Scope

Scientist improvements should remain in this problem family: post-training, calibration-driven compression of the fixed source language model without using additional supervised fine-tuning to recover quality.

## Approach Scope

In-bounds work includes alternative calibration statistics, improved compression allocation, more stable transformations, or other post-training changes that preserve the same source model and evaluation protocol.

## Out of Bounds

- Replacing the benchmark with a larger pretrained language model.
- Using external text data to train, calibrate, or tune the compressed model.
- Fine-tuning the compressed model after compression as the main source of quality recovery.
- Changing the task from language modeling perplexity to a different objective.
- Modifying `eval/` to depend on the submitted method implementation.
