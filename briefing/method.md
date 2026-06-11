# Method Summary

A3 is a post-training analytical low-rank approximation framework for Transformer components. Instead of decomposing each linear layer independently into two low-rank factors, it treats each Transformer layer as three functional components:

- QK: per-head query/key weights are fused into the bilinear attention-score map. A3 minimizes calibrated pre-softmax score error with a closed-form weighted truncated SVD using query and key/value autocorrelation matrices.
- OV: per-head value/output weights are fused into the attention-output map. A3 minimizes a per-head upper bound on output error with a calibrated activation-aware truncated SVD over the post-softmax weighted inputs.
- MLP: intermediate channels are selected with a CUR-style criterion. Each channel score is the product of calibrated intermediate activation energy and the corresponding down-projection row energy.

The reproduction implements the MHA-without-RoPE case from the paper: weighted QK SVD, weighted per-head OV SVD, and MLP channel selection. It also implements an SVD-LLM baseline that applies activation-aware low-rank approximation to each individual linear layer, so the core claim can be tested against the baseline emphasized in the paper.

Deviation from paper scale: the paper evaluates 7B-70B pretrained LLMs on WikiText-2/C4/SlimPajama and downstream tasks. This environment trains a compact byte-level decoder on WikiText-2 and then applies the same post-training compression computation.
