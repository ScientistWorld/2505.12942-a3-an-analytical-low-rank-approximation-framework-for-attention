"""A3 (Wong et al., 2025) for the MHA-NoPE case: analytical post-training low-rank
approximation of the three functional components of every Transformer layer.

* A3-QK (Theorem 2, Eq. 12-13): per head, the fused bilinear map W_qk = W_q W_k^T is
  replaced by  R_q^{-1/2} SVD_r(R_q^{1/2} W_qk R_kv^{1/2}) R_kv^{-1/2},  which minimises
  the expected pre-softmax attention-score error; the factors become the new, smaller
  query/key heads.  (Self-attention: R_q = R_kv = R_x, the LN1 output autocorrelation.)
* A3-OV (Theorem 3, Eq. 17): per head, W_vo = W_v W_o is replaced by
  R_p^{-1/2} SVD_r(R_p^{1/2} W_vo), with R_p the autocorrelation of the
  softmax-weighted inputs p_i = a'_i x; the factors become the new value/output heads.
* A3-MLP (Eq. 20-21): CUR selection of MLP intermediate channels by
  lambda_i = ||r_i||^2 ||w_i||^2 = (R_d)_ii ||W_d[i,:]||^2; the top-r channels' up/down
  weights are kept (selection only, as the paper does in practice).

Because the model divides attention scores by sqrt(head_qk_dim), the new key factors
are multiplied by sqrt(r_qk / d_qk) so the compressed logits approximate the original
ones.  Embeddings and LayerNorms are copied unchanged.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch

from data.calibration import sqrt_and_invsqrt
from data.tiny_transformer import TinyTransformerLM


def copy_common_weights(src: TinyTransformerLM, dst: torch.nn.Module) -> None:
    dst.token_emb.weight.data.copy_(src.token_emb.weight.data)
    dst.pos_emb.weight.data.copy_(src.pos_emb.weight.data)
    dst.ln_f.load_state_dict(src.ln_f.state_dict())
    for src_block, dst_block in zip(src.blocks, dst.blocks):
        dst_block.ln1.load_state_dict(src_block.ln1.state_dict())
        dst_block.ln2.load_state_dict(src_block.ln2.state_dict())


@torch.no_grad()
def a3_compress_layer(
    src_block,
    dst_block,
    stats: dict | None,
    cfg,
    qk_rank: int,
    vo_rank: int,
    mlp_rank: int,
) -> torch.Tensor:
    """Apply A3-QK, A3-OV and A3-MLP to one layer.  stats=None uses identity
    autocorrelations (no activation information; the structured-SVD baseline).
    Returns the indices of the kept MLP channels."""
    d_model, h, dq, dv = cfg.d_model, cfg.n_head, cfg.head_qk_dim, cfg.head_vo_dim
    eye = torch.eye(d_model, dtype=torch.double)
    attn_scale = math.sqrt(qk_rank / dq)

    # ---- A3-QK -------------------------------------------------------------
    if stats is None:
        r_sqrt = r_invsqrt = eye
    else:
        r_sqrt, r_invsqrt = sqrt_and_invsqrt(stats["r_x"])
    q_old = src_block.attn.q_proj.weight.detach().cpu().double().T.reshape(d_model, h, dq)
    k_old = src_block.attn.k_proj.weight.detach().cpu().double().T.reshape(d_model, h, dq)
    q_new = torch.empty(d_model, h, qk_rank, dtype=torch.double)
    k_new = torch.empty(d_model, h, qk_rank, dtype=torch.double)
    for head in range(h):
        fused = q_old[:, head, :] @ k_old[:, head, :].T
        u, s, vh = torch.linalg.svd(r_sqrt @ fused @ r_sqrt, full_matrices=False)
        s_sqrt = s[:qk_rank].sqrt()
        q_new[:, head, :] = (r_invsqrt @ u[:, :qk_rank]) * s_sqrt.unsqueeze(0)
        k_new[:, head, :] = (r_invsqrt @ vh[:qk_rank, :].T) * (s_sqrt * attn_scale).unsqueeze(0)
    dst_block.attn.q_proj.weight.data.copy_(q_new.reshape(d_model, h * qk_rank).T.float())
    dst_block.attn.k_proj.weight.data.copy_(k_new.reshape(d_model, h * qk_rank).T.float())

    # ---- A3-OV -------------------------------------------------------------
    v_old = src_block.attn.v_proj.weight.detach().cpu().double().T.reshape(d_model, h, dv)
    o_old = src_block.attn.o_proj.weight.detach().cpu().double().T.reshape(h, dv, d_model)
    v_new = torch.empty(d_model, h, vo_rank, dtype=torch.double)
    o_new = torch.empty(h, vo_rank, d_model, dtype=torch.double)
    for head in range(h):
        if stats is None:
            p_sqrt = p_invsqrt = eye
        else:
            p_sqrt, p_invsqrt = sqrt_and_invsqrt(stats["r_p"][head])
        fused = v_old[:, head, :] @ o_old[head, :, :]
        u, s, vh = torch.linalg.svd(p_sqrt @ fused, full_matrices=False)
        s_sqrt = s[:vo_rank].sqrt()
        v_new[:, head, :] = (p_invsqrt @ u[:, :vo_rank]) * s_sqrt.unsqueeze(0)
        o_new[head, :, :] = s_sqrt.unsqueeze(1) * vh[:vo_rank, :]
    dst_block.attn.v_proj.weight.data.copy_(v_new.reshape(d_model, h * vo_rank).T.float())
    dst_block.attn.o_proj.weight.data.copy_(o_new.reshape(h * vo_rank, d_model).T.float())

    # ---- A3-MLP (CUR channel selection) ---------------------------------------
    down_old = src_block.mlp.down_proj.weight.detach().cpu().double().T  # inter x d
    up_old = src_block.mlp.up_proj.weight.detach().cpu().double().T  # d x inter
    if stats is None:
        r_diag = torch.ones(down_old.shape[0], dtype=torch.double)
    else:
        r_diag = stats["g_h"].diagonal()
    lambdas = r_diag * down_old.pow(2).sum(dim=1)
    keep = torch.topk(lambdas, k=mlp_rank).indices.sort().values
    dst_block.mlp.up_proj.weight.data.copy_(up_old[:, keep].T.float())
    dst_block.mlp.down_proj.weight.data.copy_(down_old[keep, :].T.float())
    return keep


@torch.no_grad()
def compress_a3(
    model: TinyTransformerLM,
    stats: list[dict] | None,
    qk_rank: int,
    vo_rank: int,
    mlp_rank: int,
) -> TinyTransformerLM:
    """A3 with uniform per-layer ranks.  `stats` comes from data.calibration.collect_statistics."""
    model = model.cpu().eval()
    dst = TinyTransformerLM(replace(model.cfg, head_qk_dim=qk_rank, head_vo_dim=vo_rank, mlp_dim=mlp_rank))
    copy_common_weights(model, dst)
    for layer_idx, (src_block, dst_block) in enumerate(zip(model.blocks, dst.blocks)):
        layer_stats = None if stats is None else stats[layer_idx]
        a3_compress_layer(src_block, dst_block, layer_stats, model.cfg, qk_rank, vo_rank, mlp_rank)
    return dst.eval()


@torch.no_grad()
def compress_structured_svd(model: TinyTransformerLM, qk_rank: int, vo_rank: int, mlp_rank: int) -> TinyTransformerLM:
    """Baseline without activation information: plain SVD of the fused QK / OV maps
    (CLOVER-style) and weight-norm MLP channel selection, same dimensions as A3."""
    return compress_a3(model, None, qk_rank, vo_rank, mlp_rank)
