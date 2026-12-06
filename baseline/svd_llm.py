"""SVD-LLM baseline (Wang et al., 2024), the paper's main comparison.

Every linear layer W is replaced independently by two low-rank factors with the
activation-aware closed form of the paper's Eq. 8:
    W_r = R_X^{-1/2} SVD_r(R_X^{1/2} W)
(symmetric-square-root whitening; same optimum as SVD-LLM's Cholesky whitening, no
parameter-update stage).  As in the paper's comparison, one compression ratio is
applied uniformly to every linear layer: the attention projections (128x128) and the
MLP projections (128x512) each get the rank whose per-matrix parameter reduction is
as equal as possible, under the total parameter budget (`uniform_ranks`).

Two entry points:

    python -m baseline.svd_llm --workdir WORKDIR        # compressor interface (data/task_io.py),
                                                        # called via scripts/compressors/svd_llm.sh
    python -m baseline.svd_llm --source S --calibration C --out-dir D [--out-prefix P]
                                                        # builds frozen same-budget anchors
                                                        # D/P{cr10,cr20}.pt for the evaluators

Statistics come from the calibration windows only (all of them).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.calibration import collect_statistics, sqrt_and_invsqrt
from data.task_io import calibration_inputs, load_task, save_compressed
from data.tiny_transformer import LowRankLinear, LowRankTinyTransformerLM, TinyConfig, TinyTransformerLM, count_parameters

EPS = 1e-4


def _fit_lowrank_linear(src_weight: torch.Tensor, r_x: torch.Tensor, dst: LowRankLinear, rank: int) -> None:
    w = src_weight.detach().cpu().double().T  # in x out
    r_sqrt, r_invsqrt = sqrt_and_invsqrt(r_x)
    u, s, vh = torch.linalg.svd(r_sqrt @ w, full_matrices=False)
    s_sqrt = s[:rank].sqrt()
    left = (r_invsqrt @ u[:, :rank]) * s_sqrt.unsqueeze(0)
    right = s_sqrt.unsqueeze(1) * vh[:rank, :]
    dst.down.weight.data.copy_(left.T.float())
    dst.up.weight.data.copy_(right.T.float())


@torch.no_grad()
def compress_svd_llm(model: TinyTransformerLM, stats: list[dict], attn_rank: int, mlp_rank: int) -> LowRankTinyTransformerLM:
    model = model.cpu().eval()
    dst = LowRankTinyTransformerLM(model.cfg, attn_rank=attn_rank, mlp_rank=mlp_rank)
    dst.token_emb.weight.data.copy_(model.token_emb.weight.data)
    dst.pos_emb.weight.data.copy_(model.pos_emb.weight.data)
    dst.ln_f.load_state_dict(model.ln_f.state_dict())
    for src_block, dst_block, st in zip(model.blocks, dst.blocks, stats):
        dst_block.ln1.load_state_dict(src_block.ln1.state_dict())
        dst_block.ln2.load_state_dict(src_block.ln2.state_dict())
        g_h = st["g_h"] + EPS * torch.eye(st["g_h"].shape[0], dtype=torch.double)
        _fit_lowrank_linear(src_block.attn.q_proj.weight, st["r_x"], dst_block.attn.q_proj, attn_rank)
        _fit_lowrank_linear(src_block.attn.k_proj.weight, st["r_x"], dst_block.attn.k_proj, attn_rank)
        _fit_lowrank_linear(src_block.attn.v_proj.weight, st["r_x"], dst_block.attn.v_proj, attn_rank)
        _fit_lowrank_linear(src_block.attn.o_proj.weight, st["r_o"], dst_block.attn.o_proj, attn_rank)
        _fit_lowrank_linear(src_block.mlp.up_proj.weight, st["r_m"], dst_block.mlp.up_proj, mlp_rank)
        _fit_lowrank_linear(src_block.mlp.down_proj.weight, g_h, dst_block.mlp.down_proj, mlp_rank)
    return dst.eval()


def uniform_ranks(cfg: TinyConfig, max_params: int) -> tuple[int, int]:
    """Ranks (attention, MLP) of the uniform-ratio SVD-LLM under a parameter cap.

    Among all (a, m) whose model fits the cap, keep those with the most parameters
    (closest to the budget) and pick the one whose per-matrix reductions for the
    attention (d x d) and MLP (d x mlp) projections are the most equal.
    """
    d, inter, L = cfg.d_model, cfg.mlp_dim, cfg.n_layer
    attn_full = cfg.n_head * cfg.head_qk_dim
    fixed = count_parameters(LowRankTinyTransformerLM(cfg, 1, 1)) - L * (4 * (d + attn_full) + 2 * (d + inter))
    best = None
    for a in range(1, min(d, attn_full) + 1):
        for m in range(1, min(d, inter) + 1):
            params = fixed + L * (4 * a * (d + attn_full) + 2 * m * (d + inter))
            if params > max_params:
                continue
            red_a = 1 - a * (d + attn_full) / (d * attn_full)
            red_m = 1 - m * (d + inter) / (d * inter)
            key = (params, -abs(red_a - red_m))
            if best is None or key > best[0]:
                best = (key, (a, m))
    assert best is not None
    return best[1]


def _device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def compress_for_budget(model: TinyTransformerLM, stats: list[dict], max_params: int) -> tuple[LowRankTinyTransformerLM, dict]:
    a, m = uniform_ranks(model.cfg, max_params)
    svd = compress_svd_llm(model, stats, a, m)
    return svd, {"method": "svd_llm", "architecture": "lowrank", "attn_rank": a, "mlp_rank": m,
                 "parameters": count_parameters(svd), "max_params": max_params}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=None, help="compressor interface: compress WORKDIR/source.pt")
    ap.add_argument("--source", default="data/source/source.pt")
    ap.add_argument("--calibration", default="data/source/calibration.pt",
                    help=".pt holding the calibration windows (a tensor, or a dict with key 'calibration')")
    ap.add_argument("--out-dir", default="data/source")
    ap.add_argument("--out-prefix", default="svd_llm_")
    ap.add_argument("--budgets", default="10,20", help="compression budgets in percent")
    args = ap.parse_args()
    device = _device()

    if args.workdir:
        model, calib, task = load_task(args.workdir)
        stats = collect_statistics(model, calibration_inputs(calib), device)
        svd, meta = compress_for_budget(model, stats, int(task["max_params"]))
        save_compressed(args.workdir, svd, meta)
        print(json.dumps(meta), flush=True)
        return

    ckpt = torch.load(args.source, map_location="cpu", weights_only=True)
    cfg = TinyConfig.from_dict(ckpt["config"])
    model = TinyTransformerLM(cfg)
    model.load_state_dict(ckpt["state_dict"])
    n_src = count_parameters(model)
    calib = torch.load(args.calibration, map_location="cpu", weights_only=True)
    if isinstance(calib, dict):
        calib = calib["calibration"]
    stats = collect_statistics(model, calibration_inputs(calib.long()), device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for budget in [int(b) for b in args.budgets.split(",")]:
        max_params = int(n_src * (1 - budget / 100.0))
        svd, meta = compress_for_budget(model, stats, max_params)
        meta.update({"budget_percent": budget, "compression_ratio_percent": 100.0 * (1 - meta["parameters"] / n_src),
                     "n_calibration_windows": int(calib.shape[0])})
        path = out_dir / f"{args.out_prefix}cr{budget}.pt"
        torch.save({"state_dict": svd.state_dict(), "config": cfg.to_dict(), "metadata": meta}, path)
        print(json.dumps({"saved": str(path), **meta}), flush=True)


if __name__ == "__main__":
    main()
