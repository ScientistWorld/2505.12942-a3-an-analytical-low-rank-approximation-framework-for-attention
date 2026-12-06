# Method Summary (reference: A3)

A3 is a post-training, analytical low-rank approximation framework for Transformer
components. Instead of decomposing each linear layer independently into two low-rank
factors, it treats each Transformer layer as three functional components and shrinks
the hidden dimension *inside* each one:

- **QK:** each head's query/key weights are fused into a bilinear map
  W_qk = W_q W_k^T. A3 minimises the expected pre-softmax score error with the closed
  form R_x^{-1/2} SVD_r(R_x^{1/2} W_qk R_x^{1/2}) R_x^{-1/2}, where R_x is the
  autocorrelation of the attention input. The factors become narrower query/key heads.
  The key factor is rescaled by sqrt(r/32), because the model divides scores by the
  square root of the head width.
- **OV:** each head's value/output weights are fused into W_vo = W_v W_o and
  approximated by R_p^{-1/2} SVD_r(R_p^{1/2} W_vo), where R_p is the autocorrelation of
  the softmax-weighted inputs. The factors become narrower value/output heads.
- **MLP:** CUR-style channel selection. Channel i scores (R_h)_ii · ||W_down[i,:]||²;
  the top-r channels' up and down weights are kept (selection only, as the paper does
  in practice).

Reference recipe (`scripts/method.sh` → `method/run_reproduction.py`):
- Input: the frozen source `data/source/source.pt`.
- Calibration: 64 random 32×128-byte windows of the train split (262,144 tokens, the
  paper's token count), with statistics accumulated in float64.
- Ranks are uniform across layers. The reference enumerates every equal-budget
  candidate (qk and vo chosen independently on the even grid 16..32, the widest MLP
  that fits; 60 candidates at 10%, 81 at 20%) and keeps the one with the lowest
  validation perplexity. This is the paper's Appendix D rank allocation, restricted to
  uniform-across-layer ranks.
- Outputs: `checkpoints/cr10/a3.pt`, `checkpoints/cr20/a3.pt`.

Baselines (same script):
- `svd_llm`: per-linear-layer activation-aware truncated SVD (the paper's Eq. 8), with
  one compression ratio applied uniformly to every matrix: ranks 59/90
  (attention/MLP) at 10%, 51/80 at 20%. Each has exactly A3's parameter count. The
  gym's fixed anchors are this baseline.
- `structured_svd`: the A3 structure without activation information (identity
  autocorrelations, i.e. CLOVER-style SVD and weight-norm MLP selection), with the
  same rank selection.

Departures from the paper:
- Scale: one 0.84M-parameter byte-level MHA-NoPE decoder instead of 7–70B LLaMA/MPT
  models.
- Calibration on WikiText-2 instead of SlimPajama.
- Byte-level perplexity on WikiText-2 test only.
- The MHA-NoPE case only, where A3-QK/OV are exact closed forms; the RoPE/GQA
  adaptations are not exercised.
