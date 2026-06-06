# Research Direction

## Research Problem

This benchmark studies post-training compression for Transformer language models. The question is how to reduce attention and MLP internal dimensions after training while preserving language-modeling quality and reducing model size.

## Core Contribution

The paper's contribution is component-aware analytical low-rank approximation for Transformer internals. Scientist improvements should remain in this problem family: post-training, calibration-driven compression of attention and feed-forward components without using additional supervised fine-tuning to recover quality.

## Approach Scope

In-bounds work includes alternative analytical objectives, better calibration statistics, improved rank/channel allocation, more stable matrix decompositions, or other post-training transformations that preserve the same source model and evaluation protocol.

## Out of Bounds

- Replacing the benchmark with a larger pretrained language model.
- Using external text data to train, calibrate, or tune the compressed model.
- Fine-tuning the compressed model after compression as the main source of quality recovery.
- Changing the task from language modeling perplexity to a different objective.
- Modifying `eval/` to depend on the submitted method implementation.
