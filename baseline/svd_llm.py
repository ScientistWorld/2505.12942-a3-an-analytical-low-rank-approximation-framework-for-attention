from __future__ import annotations

import torch

from data.tiny_transformer import LowRankLinear, LowRankTinyTransformerLM, TinyTransformerLM


def _covariance(samples: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = samples.reshape(-1, samples.shape[-1]).double()
    cov = (x.T @ x) / max(1, x.shape[0])
    return cov + eps * torch.eye(cov.shape[0], dtype=torch.double)


def _sqrt_and_invsqrt(cov: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
    vals, vecs = torch.linalg.eigh(cov)
    vals = vals.clamp_min(eps)
    sqrt = (vecs * vals.sqrt().unsqueeze(0)) @ vecs.T
    invsqrt = (vecs * vals.rsqrt().unsqueeze(0)) @ vecs.T
    return sqrt, invsqrt


def _fit_lowrank_linear(src_weight: torch.Tensor, inputs: torch.Tensor, dst: LowRankLinear, rank: int) -> None:
    # SVD-LLM uses the activation-aware linear-layer objective from Eq. 8.
    w = src_weight.detach().double().T
    r_sqrt, r_invsqrt = _sqrt_and_invsqrt(_covariance(inputs))
    weighted = r_sqrt @ w
    u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
    s_sqrt = s[:rank].sqrt()
    left = (r_invsqrt @ u[:, :rank]) * s_sqrt.unsqueeze(0)
    right = s_sqrt.unsqueeze(1) * vh[:rank, :]
    dst.down.weight.data.copy_(left.T.float())
    dst.up.weight.data.copy_(right.T.float())


@torch.no_grad()
def compress_svd_llm(
    model: TinyTransformerLM,
    calibration: list[dict[str, list[torch.Tensor]]],
    attn_rank: int,
    mlp_rank: int,
) -> LowRankTinyTransformerLM:
    dst = LowRankTinyTransformerLM(model.cfg, attn_rank=attn_rank, mlp_rank=mlp_rank)
    dst.token_emb.weight.data.copy_(model.token_emb.weight.data)
    dst.pos_emb.weight.data.copy_(model.pos_emb.weight.data)
    dst.ln_f.load_state_dict(model.ln_f.state_dict())

    for src_block, dst_block, cal in zip(model.blocks, dst.blocks, calibration):
        dst_block.ln1.load_state_dict(src_block.ln1.state_dict())
        dst_block.ln2.load_state_dict(src_block.ln2.state_dict())

        attn_input = torch.cat(cal["attn_input"], dim=0)
        o_input = torch.cat(cal["o_input"], dim=0)
        mlp_input = torch.cat(cal["mlp_input"], dim=0)
        mlp_hidden = torch.cat(cal["mlp_hidden"], dim=0)

        _fit_lowrank_linear(src_block.attn.q_proj.weight, attn_input, dst_block.attn.q_proj, attn_rank)
        _fit_lowrank_linear(src_block.attn.k_proj.weight, attn_input, dst_block.attn.k_proj, attn_rank)
        _fit_lowrank_linear(src_block.attn.v_proj.weight, attn_input, dst_block.attn.v_proj, attn_rank)
        _fit_lowrank_linear(src_block.attn.o_proj.weight, o_input, dst_block.attn.o_proj, attn_rank)
        _fit_lowrank_linear(src_block.mlp.up_proj.weight, mlp_input, dst_block.mlp.up_proj, mlp_rank)
        _fit_lowrank_linear(src_block.mlp.down_proj.weight, mlp_hidden, dst_block.mlp.down_proj, mlp_rank)

    return dst
