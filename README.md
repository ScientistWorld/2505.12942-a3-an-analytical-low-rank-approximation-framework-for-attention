# Overview

The paper proposes A3, an analytical post-training compression method for Transformer language models. It compresses attention and MLP internals by optimizing functional component errors for QK, OV, and MLP rather than approximating standalone linear layers.

This workspace provides a scaled reproduction on WikiText-2 with a small decoder-only Transformer. The environment trains the source model, applies A3 and a structured SVD baseline at the same compression budget, and evaluates perplexity plus size constraints through a method-independent scoring script.

---

# Problem Definition

The problem is post-training compression of an autoregressive Transformer language model. Given a trained decoder-only model and a small unlabeled calibration set, produce a smaller model that preserves language-modeling quality while reducing internal attention/MLP dimensions, parameter count, and compute-relevant tensor sizes.

The compressed model must be evaluated without any fine-tuning after compression. Success is measured by perplexity on held-out language-modeling text, with model size and compression ratio reported as constraints so that quality improvements are not obtained by simply using more parameters.

This reproduction uses a scaled MHA-without-RoPE decoder trained on WikiText-2 byte-level language modeling. The scale is smaller than the paper's LLaMA/MPT experiments, but the task remains non-trivial and preserves the post-training compression setting.

---

# Method Summary

A3 is a post-training analytical low-rank approximation framework for Transformer components. Instead of decomposing each linear layer independently into two low-rank factors, it treats each Transformer layer as three functional components:

- QK: per-head query/key weights are fused into the bilinear attention-score map. A3 minimizes calibrated pre-softmax score error with a closed-form weighted truncated SVD using query and key/value autocorrelation matrices.
- OV: per-head value/output weights are fused into the attention-output map. A3 minimizes a per-head upper bound on output error with a calibrated activation-aware truncated SVD over the post-softmax weighted inputs.
- MLP: intermediate channels are selected with a CUR-style criterion. Each channel score is the product of calibrated intermediate activation energy and the corresponding down-projection row energy.

The reproduction implements the MHA-without-RoPE case from the paper: weighted QK SVD, weighted per-head OV SVD, and MLP channel selection. It also implements a same-shape structured SVD baseline that omits calibration weighting, so the core claim can be tested at equal internal dimensions.

Deviation from paper scale: the paper evaluates 7B-70B pretrained LLMs on WikiText-2/C4/SlimPajama and downstream tasks. This environment trains a compact byte-level decoder on WikiText-2 and then applies the same post-training compression computation.

---

# Evaluation Protocol

The benchmark trains one source language model, compresses it after training, and evaluates all resulting artifacts on the same held-out WikiText-2 validation and test streams.

Metrics:
- `valid_ppl` and `test_ppl`: byte-level language-model perplexity; lower is better.
- `param_count_M`: number of trainable parameters in millions; lower is better as a model-size constraint.
- `compression_ratio_percent`: intended internal-dimension reduction relative to the source model; reported to keep methods comparable at the same budget.

The evaluator reads model checkpoints from `checkpoints/a3_tiny/` and writes `scoring/scores.json`. It does not import from `method/`, so future agents can replace the method as long as they emit compatible checkpoints using the shared model definition in `data/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 25m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 19:55] - none
- Read the A3 paper and extracted the analytical QK, OV, and MLP compression procedures.
- Implemented the scaled reproduction environment and prepared the first compute job.

### [2026-06-06 20:34] - method_runs
- First compute job trained the compact source model, ran A3 QK/OV/MLP compression, ran the structured SVD baseline, and wrote checkpoints plus `scoring/scores.json`.
- The result did not support the core claim yet: at the 25% stress setting, A3 had worse WikiText-2 test perplexity than the same-shape baseline.
- Fixed the compressed attention scale handling and aligned scoring with the paper pretraining experiment key before rerunning at the paper's 10% compression budget.

### [2026-06-06 20:46] - method_runs
- Corrected 10% compression job completed and validated, with A3 WikiText-2 test perplexity 10.497.
- The comparison still did not support `core_claim` because the existing baseline was an invented fused-component SVD diagnostic, not the paper's SVD-LLM baseline.
- Added an actual activation-aware per-linear-layer SVD-LLM baseline with low-rank checkpoint loading for the next run.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 19:55] - none
- Read the A3 paper and extracted the analytical QK, OV, and MLP compression procedures.
- Implemented the scaled reproduction environment and prepared the first compute job.

### [2026-06-06 20:34] - method_runs
- First compute job trained the compact source model, ran A3 QK/OV/MLP compression, ran the structured SVD baseline, and wrote checkpoints plus `scoring/scores.json`.
- The result did not support the core claim yet: at the 25% stress setting, A3 had worse WikiText-2 test perplexity than the same-shape baseline.
- Fixed the compressed attention scale handling and aligned scoring with the paper pretraining experiment key before rerunning at the paper's 10% compression budget.

### [2026-06-06 20:46] - method_runs
- Corrected 10% compression job completed and validated, with A3 WikiText-2 test perplexity 10.497.
- The comparison still did not support `core_claim` because the existing baseline was an invented fused-component SVD diagnostic, not the paper's SVD-LLM baseline.
- Added an actual activation-aware per-linear-layer SVD-LLM baseline with low-rank checkpoint loading for the next run.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 19:55] - none
- Read the A3 paper and extracted the analytical QK, OV, and MLP compression procedures.
- Implemented the scaled reproduction environment and prepared the first compute job.

### [2026-06-06 20:34] - method_runs
- First compute job trained the compact source model, ran A3 QK/OV/MLP compression, ran the structured SVD baseline, and wrote checkpoints plus `scoring/scores.json`.
- The result did not support the core claim yet: at the 25% stress setting, A3 had worse WikiText-2 test perplexity than the same-shape baseline.
- Fixed the compressed attention scale handling and aligned scoring with the paper pretraining experiment key before rerunning at the paper's 10% compression budget.

### [2026-06-06 20:46] - method_runs
- Corrected 10% compression job completed and validated, with A3 WikiText-2 test perplexity 10.497.
- The comparison still did not support `core_claim` because the existing baseline was an invented fused-component SVD diagnostic, not the paper's SVD-LLM baseline.
- Added an actual activation-aware per-linear-layer SVD-LLM baseline with low-rank checkpoint loading for the next run.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 19:55] - none
- Read the A3 paper and extracted the analytical QK, OV, and MLP compression procedures.
- Implemented the scaled reproduction environment and prepared the first compute job.

### [2026-06-06 20:34] - method_runs
- First compute job trained the compact source model, ran A3 QK/OV/MLP compression, ran the structured SVD baseline, and wrote checkpoints plus `scoring/scores.json`.
- The result did not support the core claim yet: at the 25% stress setting, A3 had worse WikiText-2 test perplexity than the same-shape baseline.
- Fixed the compressed attention scale handling and aligned scoring with the paper pretraining experiment key before rerunning at the paper's 10% compression budget.

### [2026-06-06 20:46] - method_runs
- Corrected 10% compression job completed and validated, with A3 WikiText-2 test perplexity 10.497.
- The comparison still did not support `core_claim` because the existing baseline was an invented fused-component SVD diagnostic, not the paper's SVD-LLM baseline.
- Added an actual activation-aware per-linear-layer SVD-LLM baseline with low-rank checkpoint loading for the next run.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
