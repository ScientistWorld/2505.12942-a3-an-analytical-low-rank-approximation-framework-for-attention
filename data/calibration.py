"""Generic activation second-moment statistics for post-training compression.

Collected from a source model on unlabeled calibration windows.  Every
activation-aware compressor in this workspace (the proposed method and the
SVD-LLM baseline) consumes these statistics; they are method-agnostic.

All statistics are accumulated in float64 (as the paper does) on the device
the model runs on, so memory stays constant in the number of calibration
batches.  Per layer the returned dict holds

    r_x : E[x x^T] of the attention input (post-LN1)            + eps * I
    r_p : per-head E[p p^T], p = softmax-weighted sum of inputs  + eps * I
    r_o : E[y y^T] of the output-projection input                + eps * I
    r_m : E[m m^T] of the MLP input (post-LN2)                   + eps * I
    g_h : E[h h^T] of the MLP hidden (post-activation), no ridge
    n_tokens : number of calibration tokens
"""
from __future__ import annotations

import torch

from data.tiny_transformer import TinyTransformerLM
from data.wikitext_bytes import make_batch

EPS = 1e-4


def calibration_batches(
    tokens: torch.Tensor,
    n_batches: int,
    batch_size: int = 32,
    seq_len: int = 128,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Deterministic random calibration windows (inputs only) from a token stream."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return [
        make_batch(tokens, batch_size, seq_len, torch.device("cpu"), generator=generator)[0]
        for _ in range(n_batches)
    ]


def _empty_layer_stats(cfg, device: torch.device) -> dict:
    d = cfg.d_model
    h = cfg.n_head
    z = lambda *shape: torch.zeros(*shape, dtype=torch.double, device=device)  # noqa: E731
    return {
        "r_x": z(d, d),
        "r_p": z(h, d, d),
        "r_o": z(h * cfg.head_vo_dim, h * cfg.head_vo_dim),
        "r_m": z(d, d),
        "g_h": z(cfg.mlp_dim, cfg.mlp_dim),
        "n_tokens": 0,
    }


def _accumulate(stats: dict, layer_collect: dict, device: torch.device) -> None:
    a = torch.cat(layer_collect["attn_input"]).to(device).double()
    a = a.reshape(-1, a.shape[-1])
    p = torch.cat(layer_collect["ov_inputs"]).to(device).double()  # B, H, T, d
    o = torch.cat(layer_collect["o_input"]).to(device).double()
    o = o.reshape(-1, o.shape[-1])
    m = torch.cat(layer_collect["mlp_input"]).to(device).double()
    m = m.reshape(-1, m.shape[-1])
    hid = torch.cat(layer_collect["mlp_hidden"]).to(device).double()
    hid = hid.reshape(-1, hid.shape[-1])
    stats["n_tokens"] += a.shape[0]
    stats["r_x"] += a.T @ a
    for head in range(p.shape[1]):
        ph = p[:, head].reshape(-1, p.shape[-1])
        stats["r_p"][head] += ph.T @ ph
    stats["r_o"] += o.T @ o
    stats["r_m"] += m.T @ m
    stats["g_h"] += hid.T @ hid


def _finalize(stats: dict) -> dict:
    n = max(1, stats["n_tokens"])
    out = {"n_tokens": stats["n_tokens"]}
    for key in ("r_x", "r_o", "r_m"):
        mat = stats[key] / n
        out[key] = (mat + EPS * torch.eye(mat.shape[0], dtype=torch.double, device=mat.device)).cpu()
    r_p = stats["r_p"] / n
    eye = torch.eye(r_p.shape[-1], dtype=torch.double, device=r_p.device)
    out["r_p"] = (r_p + EPS * eye.unsqueeze(0)).cpu()
    out["g_h"] = (stats["g_h"] / n).cpu()
    return out


@torch.no_grad()
def collect_statistics(model: TinyTransformerLM, batches: list[torch.Tensor], device: torch.device) -> list[dict]:
    """Statistics of every layer of `model`, each layer fed by the model's own earlier layers."""
    model = model.to(device).eval()
    stats = [_empty_layer_stats(model.cfg, device) for _ in model.blocks]
    for idx in batches:
        collect: dict = {}
        model(idx.to(device), collect=collect)
        for layer_idx, layer_collect in enumerate(collect["layers"]):
            _accumulate(stats[layer_idx], layer_collect, device)
    return [_finalize(s) for s in stats]


@torch.no_grad()
def layer_statistics(
    source: TinyTransformerLM,
    layer: int,
    batches: list[torch.Tensor],
    device: torch.device,
    prefix_blocks=None,
) -> dict:
    """Statistics of source layer `layer` when its input comes from `prefix_blocks`.

    `prefix_blocks` defaults to the source's own blocks; passing the blocks of a
    partially compressed model gives drift-aware (sequential) statistics.
    """
    source = source.to(device).eval()
    blocks = source.blocks if prefix_blocks is None else prefix_blocks
    stats = _empty_layer_stats(source.cfg, device)
    for idx in batches:
        idx = idx.to(device)
        pos = torch.arange(idx.shape[1], device=device)
        x = source.token_emb(idx) + source.pos_emb(pos)[None, :, :]
        for i in range(layer):
            x = blocks[i](x)
        collect: dict = {}
        source.blocks[layer](x, collect)
        _accumulate(stats, collect["layers"][0], device)
    return _finalize(stats)


def sqrt_and_invsqrt(cov: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
    """Unique symmetric square root and inverse square root of an SPD matrix (via eigh)."""
    vals, vecs = torch.linalg.eigh(cov)
    vals = vals.clamp_min(eps)
    sqrt = (vecs * vals.sqrt().unsqueeze(0)) @ vecs.T
    invsqrt = (vecs * vals.rsqrt().unsqueeze(0)) @ vecs.T
    return sqrt, invsqrt
