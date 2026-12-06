# Overview

The paper proposes A3, an analytical post-training compression method for Transformer
language models. It compresses attention and MLP internals by minimising the error of
each functional component (QK, OV, MLP), rather than approximating standalone linear
layers.

This workspace is a scaled reproduction. A method is a compressor program
(`scripts/compressors/<name>.sh`). It is given a frozen byte-level decoder and 128
calibration windows, and returns a model with 10% or 20% fewer parameters. The
development evaluator runs every compressor on the public source model in
`data/source/`. The hidden test runs it on two hidden source models of the same kind
that no compressor has seen.

Every result is scored on held-out WikiText-2 perplexity by a method-independent
evaluator. The evaluator holds its own source models, calibration windows, fixed
same-budget SVD-LLM comparison models and test text. A3 and the baselines, including the
paper's main comparison SVD-LLM, ship as compressors.
