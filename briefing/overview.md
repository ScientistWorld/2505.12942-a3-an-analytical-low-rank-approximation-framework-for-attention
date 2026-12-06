# Overview

The paper proposes A3, an analytical post-training compression method for Transformer
language models. It compresses attention and MLP internals by minimising the error of
each functional component (QK, OV, MLP), rather than approximating standalone linear
layers.

This workspace is a scaled reproduction. One frozen byte-level decoder (trained on
WikiText-2, shipped in `data/source/`) is compressed to 10% and 20% fewer parameters
by A3 and by baselines, including the paper's main comparison, SVD-LLM. Every result is
scored on held-out WikiText-2 test perplexity by a method-independent evaluator that
holds its own copies of the source model, the fixed same-budget SVD-LLM anchors and the
test text.
