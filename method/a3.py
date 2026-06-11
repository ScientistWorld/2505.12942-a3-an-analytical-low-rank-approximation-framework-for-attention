from __future__ import annotations

import math
from dataclasses import replace

import torch
from data.tiny_transformer import TinyTransformerLM


def _covariance(samples: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = samples.reshape(-1, samples.shape[-1]).double()
    cov = (x.T @ x) / max(1, x.shape[0])
    cov = cov + eps * torch.eye(cov.shape[0], dtype=torch.double)
    return cov


def _sqrt_and_invsqrt(cov: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
    vals, vecs = torch.linalg.eigh(cov)
    vals = vals.clamp_min(eps)
    sqrt = (vecs * vals.sqrt().unsqueeze(0)) @ vecs.T
    invsqrt = (vecs * vals.rsqrt().unsqueeze(0)) @ vecs.T
    return sqrt, invsqrt


@torch.no_grad()
def collect_calibration(model: TinyTransformerLM, batches: list[torch.Tensor], device: torch.device) -> list[dict]:
    model.eval()
    n_layer = len(model.blocks)
    stores = [
        {"attn_input": [], "ov_inputs": [], "o_input": [], "mlp_input": [], "mlp_hidden": []}
        for _ in range(n_layer)
    ]
    for x in batches:
        collect: dict = {}
        model(x.to(device), collect=collect)
        for layer_idx, layer_data in enumerate(collect["layers"]):
            for key in stores[layer_idx]:
                stores[layer_idx][key].extend(layer_data[key])
    return stores


def _copy_common_weights(src: TinyTransformerLM, dst: TinyTransformerLM) -> None:
    dst.token_emb.weight.data.copy_(src.token_emb.weight.data)
    dst.pos_emb.weight.data.copy_(src.pos_emb.weight.data)
    dst.ln_f.load_state_dict(src.ln_f.state_dict())
    for src_block, dst_block in zip(src.blocks, dst.blocks):
        dst_block.ln1.load_state_dict(src_block.ln1.state_dict())
        dst_block.ln2.load_state_dict(src_block.ln2.state_dict())


def compress_a3(
    model: TinyTransformerLM,
    calibration: list[dict],
    qk_rank: int,
    vo_rank: int,
    mlp_rank: int,
    mlp_cur_scale: bool = False,
) -> TinyTransformerLM:
    """Paper A3 for MHA-NoPE: weighted QK SVD, per-head OV SVD, CUR MLP channel selection."""
    src_cfg = model.cfg
    dst_cfg = replace(src_cfg, head_qk_dim=qk_rank, head_vo_dim=vo_rank, mlp_dim=mlp_rank)
    dst = TinyTransformerLM(dst_cfg)
    _copy_common_weights(model, dst)
    d_model = src_cfg.d_model
    h = src_cfg.n_head
    dq = src_cfg.head_qk_dim
    dv = src_cfg.head_vo_dim
    attn_scale = math.sqrt(qk_rank / dq)
    for layer_idx, (src_block, dst_block) in enumerate(zip(model.blocks, dst.blocks)):
        cal = calibration[layer_idx]
        x_attn = torch.cat(cal["attn_input"], dim=0)
        r_x = _covariance(x_attn)
        r_sqrt, r_invsqrt = _sqrt_and_invsqrt(r_x)
        q_old = src_block.attn.q_proj.weight.detach().double().T.reshape(d_model, h, dq)
        k_old = src_block.attn.k_proj.weight.detach().double().T.reshape(d_model, h, dq)
        q_new = torch.empty(d_model, h, qk_rank, dtype=torch.double)
        k_new = torch.empty(d_model, h, qk_rank, dtype=torch.double)
        for head in range(h):
            fused = q_old[:, head, :] @ k_old[:, head, :].T
            weighted = r_sqrt @ fused @ r_sqrt
            u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
            s_sqrt = s[:qk_rank].sqrt()
            q_new[:, head, :] = (r_invsqrt @ u[:, :qk_rank]) * s_sqrt.unsqueeze(0)
            k_new[:, head, :] = (r_invsqrt @ vh[:qk_rank, :].T) * (s_sqrt * attn_scale).unsqueeze(0)
        dst_block.attn.q_proj.weight.data.copy_(q_new.reshape(d_model, h * qk_rank).T.float())
        dst_block.attn.k_proj.weight.data.copy_(k_new.reshape(d_model, h * qk_rank).T.float())

        v_old = src_block.attn.v_proj.weight.detach().double().T.reshape(d_model, h, dv)
        o_old = src_block.attn.o_proj.weight.detach().double().T.reshape(h, dv, d_model)
        v_new = torch.empty(d_model, h, vo_rank, dtype=torch.double)
        o_new = torch.empty(h, vo_rank, d_model, dtype=torch.double)
        p_all = torch.cat(cal["ov_inputs"], dim=0)
        for head in range(h):
            p_head = p_all[:, head, :, :]
            r_p = _covariance(p_head)
            p_sqrt, p_invsqrt = _sqrt_and_invsqrt(r_p)
            fused = v_old[:, head, :] @ o_old[head, :, :]
            weighted = p_sqrt @ fused
            u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
            s_sqrt = s[:vo_rank].sqrt()
            v_new[:, head, :] = (p_invsqrt @ u[:, :vo_rank]) * s_sqrt.unsqueeze(0)
            o_new[head, :, :] = s_sqrt.unsqueeze(1) * vh[:vo_rank, :]
        dst_block.attn.v_proj.weight.data.copy_(v_new.reshape(d_model, h * vo_rank).T.float())
        dst_block.attn.o_proj.weight.data.copy_(o_new.reshape(h * vo_rank, d_model).T.float())

        hidden = torch.cat(cal["mlp_hidden"], dim=0)
        r_hidden_diag = hidden.reshape(-1, hidden.shape[-1]).double().pow(2).mean(dim=0)
        down_old = src_block.mlp.down_proj.weight.detach().double().T
        up_old = src_block.mlp.up_proj.weight.detach().double().T
        lambdas = r_hidden_diag * down_old.pow(2).sum(dim=1)
        keep = torch.topk(lambdas, k=mlp_rank).indices.sort().values
        dst_block.mlp.up_proj.weight.data.copy_(up_old[:, keep].T.float())
        down_selected = down_old[keep, :]
        if mlp_cur_scale:
            # Eq. 21 uses a diagonal U on selected intermediate activations.
            # Treat lambda_i / sum(lambda) as the deterministic CUR sampling
            # probability and fold U into the retained down-projection rows.
            probs = lambdas / lambdas.sum().clamp_min(1e-12)
            cur_scale = 1.0 / (mlp_rank * probs[keep].clamp_min(1e-12))
            down_selected = down_selected * cur_scale.unsqueeze(1)
        dst_block.mlp.down_proj.weight.data.copy_(down_selected.T.float())
    return dst


def compress_structured_svd(model: TinyTransformerLM, qk_rank: int, vo_rank: int, mlp_rank: int) -> TinyTransformerLM:
    """No-activation structured SVD/CUR baseline at the same internal dimensions as A3."""
    src_cfg = model.cfg
    dst_cfg = replace(src_cfg, head_qk_dim=qk_rank, head_vo_dim=vo_rank, mlp_dim=mlp_rank)
    dst = TinyTransformerLM(dst_cfg)
    _copy_common_weights(model, dst)
    d_model = src_cfg.d_model
    h = src_cfg.n_head
    dq = src_cfg.head_qk_dim
    dv = src_cfg.head_vo_dim
    attn_scale = math.sqrt(qk_rank / dq)
    for src_block, dst_block in zip(model.blocks, dst.blocks):
        q_old = src_block.attn.q_proj.weight.detach().double().T.reshape(d_model, h, dq)
        k_old = src_block.attn.k_proj.weight.detach().double().T.reshape(d_model, h, dq)
        q_new = torch.empty(d_model, h, qk_rank, dtype=torch.double)
        k_new = torch.empty(d_model, h, qk_rank, dtype=torch.double)
        for head in range(h):
            u, s, vh = torch.linalg.svd(q_old[:, head, :] @ k_old[:, head, :].T, full_matrices=False)
            s_sqrt = s[:qk_rank].sqrt()
            q_new[:, head, :] = u[:, :qk_rank] * s_sqrt.unsqueeze(0)
            k_new[:, head, :] = vh[:qk_rank, :].T * (s_sqrt * attn_scale).unsqueeze(0)
        dst_block.attn.q_proj.weight.data.copy_(q_new.reshape(d_model, h * qk_rank).T.float())
        dst_block.attn.k_proj.weight.data.copy_(k_new.reshape(d_model, h * qk_rank).T.float())

        v_old = src_block.attn.v_proj.weight.detach().double().T.reshape(d_model, h, dv)
        o_old = src_block.attn.o_proj.weight.detach().double().T.reshape(h, dv, d_model)
        v_new = torch.empty(d_model, h, vo_rank, dtype=torch.double)
        o_new = torch.empty(h, vo_rank, d_model, dtype=torch.double)
        for head in range(h):
            u, s, vh = torch.linalg.svd(v_old[:, head, :] @ o_old[head, :, :], full_matrices=False)
            s_sqrt = s[:vo_rank].sqrt()
            v_new[:, head, :] = u[:, :vo_rank] * s_sqrt.unsqueeze(0)
            o_new[head, :, :] = s_sqrt.unsqueeze(1) * vh[:vo_rank, :]
        dst_block.attn.v_proj.weight.data.copy_(v_new.reshape(d_model, h * vo_rank).T.float())
        dst_block.attn.o_proj.weight.data.copy_(o_new.reshape(h * vo_rank, d_model).T.float())

        down_old = src_block.mlp.down_proj.weight.detach().double().T
        up_old = src_block.mlp.up_proj.weight.detach().double().T
        scores = down_old.pow(2).sum(dim=1)
        keep = torch.topk(scores, k=mlp_rank).indices.sort().values
        dst_block.mlp.up_proj.weight.data.copy_(up_old[:, keep].T.float())
        dst_block.mlp.down_proj.weight.data.copy_(down_old[keep, :].T.float())
    return dst
