# Problem Definition

The problem is post-training compression of an autoregressive Transformer language model. Given a trained decoder-only model and a small unlabeled calibration set, produce a smaller model that preserves language-modeling quality while reducing internal attention/MLP dimensions, parameter count, and compute-relevant tensor sizes.

The compressed model must be evaluated without any fine-tuning after compression. Success is measured by perplexity on held-out language-modeling text, with model size and compression ratio reported as constraints so that quality improvements are not obtained by simply using more parameters.

This reproduction uses a scaled MHA-without-RoPE decoder trained on WikiText-2 byte-level language modeling. The scale is smaller than the paper's LLaMA/MPT experiments, but the task remains non-trivial and preserves the post-training compression setting.
