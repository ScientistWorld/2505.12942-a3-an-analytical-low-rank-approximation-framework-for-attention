# Overview

The paper proposes A3, an analytical post-training compression method for Transformer language models. It compresses attention and MLP internals by optimizing functional component errors for QK, OV, and MLP rather than approximating standalone linear layers.

This workspace provides a scaled reproduction on WikiText-2 with a small decoder-only Transformer. The environment trains the source model, applies A3 and an activation-aware SVD-LLM baseline at the same compression budget, and evaluates perplexity plus size constraints through a method-independent scoring script.
