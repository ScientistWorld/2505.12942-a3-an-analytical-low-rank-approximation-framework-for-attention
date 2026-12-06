"""Reference compressors in the gym's compressor interface (data/task_io.py).

    python -m method.compress --method a3 --workdir WORKDIR              # scripts/compressors/a3.sh
    python -m method.compress --method structured_svd --workdir WORKDIR  # scripts/compressors/structured_svd.sh

* Statistics: every calibration window the evaluator hands over (128 windows of 128
  tokens), activations of the uncompressed source, accumulated in float64.
* A3 (method/a3.py): A3-QK, A3-OV and A3-MLP applied to every layer with ranks that
  are uniform across layers.  How the budget is split between the three components is
  not fixed by the paper; the (qk, vo, mlp) triple is chosen among all equal-budget
  candidates (qk and vo even in [16, 32], the MLP width filling the rest of the budget)
  by the lowest next-token NLL on the calibration windows.
* structured_svd: the same pipeline with identity autocorrelations (no activation
  information; the paper's CLOVER / weight-norm ablation), same selection.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace

import torch

from data.calibration import collect_statistics
from data.task_io import calibration_inputs, load_task, save_compressed, windows_nll
from data.tiny_transformer import TinyConfig, TinyTransformerLM, count_parameters
from method.a3 import compress_a3, compress_structured_svd


def dense_params(cfg: TinyConfig, qk: int, vo: int, mlp: int) -> int:
    return count_parameters(TinyTransformerLM(replace(cfg, head_qk_dim=qk, head_vo_dim=vo, mlp_dim=mlp)))


def equal_budget_grid(cfg: TinyConfig, max_params: int) -> list[tuple[int, int, int]]:
    """Every (qk, vo, mlp) with qk and vo even in [16, head_dim] (chosen independently) and
    the widest MLP that fits the budget (at most the source's MLP width)."""
    grid = []
    for qk in range(16, cfg.head_qk_dim + 1, 2):
        for vo in range(16, cfg.head_vo_dim + 1, 2):
            base = dense_params(cfg, qk, vo, 1)
            per_channel = dense_params(cfg, qk, vo, 2) - base
            mlp = 1 + (max_params - base) // per_channel
            if 1 <= mlp <= cfg.mlp_dim:
                grid.append((qk, vo, int(mlp)))
    return grid


def select(build, grid, windows, device):
    """Candidate with the lowest NLL on `windows`; returns (model, ranks, nll, records)."""
    best, records = None, []
    for ranks in grid:
        cand = build(*ranks)
        nll = windows_nll(cand, windows, device)
        cand.cpu()
        records.append({"ranks": list(ranks), "calib_nll": nll})
        if best is None or nll < best[2]:
            best = (cand, ranks, nll)
    return best[0], best[1], best[2], records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["a3", "structured_svd"], required=True)
    ap.add_argument("--workdir", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    source, calib, task = load_task(args.workdir)
    max_params = int(task["max_params"])
    grid = equal_budget_grid(source.cfg, max_params)
    if args.method == "a3":
        stats = collect_statistics(source, calibration_inputs(calib), device)
        source.cpu()
        build = lambda q, v, m: compress_a3(source, stats, q, v, m)  # noqa: E731
    else:
        build = lambda q, v, m: compress_structured_svd(source, q, v, m)  # noqa: E731
    model, ranks, nll, records = select(build, grid, calib, device)
    n = count_parameters(model)
    assert n <= max_params, (n, max_params)
    info = {"method": args.method, "ranks_qk_vo_mlp": list(ranks), "calib_nll": nll, "calib_ppl": math.exp(nll),
            "parameters": n, "max_params": max_params, "n_candidates": len(grid), "candidates": records}
    save_compressed(args.workdir, model, info)
    print(json.dumps({k: v for k, v in info.items() if k != "candidates"}), flush=True)


if __name__ == "__main__":
    main()
