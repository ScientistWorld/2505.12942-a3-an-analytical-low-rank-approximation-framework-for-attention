"""Reference reproduction: compress the gym's frozen source model with A3 and the
baselines at the 10% and 20% parameter budgets.

    python -m method.run_reproduction            # writes checkpoints/cr10/*.pt, checkpoints/cr20/*.pt

* The source model is the frozen data/source/source.pt (never retrained here).
* Calibration: 64 random 32 x 128-token windows of the WikiText-2 train split
  (262,144 tokens, the same token count as the paper's 128 x 2048), fixed seed.
* A3 ranks are uniform across layers.  Following the paper's Appendix D (rank
  allocation), the (qk, vo, mlp) triple is chosen among all equal-budget candidates
  (qk and vo independently on the even grid 16..32, MLP width filling the rest of the
  budget) by the lowest validation-split perplexity.  The structured-SVD baseline gets the same
  selection.  SVD-LLM uses the paper's uniform per-matrix compression ratio.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from baseline.svd_llm import compress_svd_llm, uniform_ranks
from data.calibration import calibration_batches, collect_statistics
from data.tiny_transformer import TinyConfig, TinyTransformerLM, count_parameters
from data.wikitext_bytes import load_split, split_nll
from method.a3 import compress_a3, compress_structured_svd


def load_source(path: str | Path) -> TinyTransformerLM:
    ckpt = torch.load(path, map_location="cpu")
    model = TinyTransformerLM(TinyConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def dense_params(cfg: TinyConfig, qk: int, vo: int, mlp: int) -> int:
    from dataclasses import replace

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


def save(path: Path, model: torch.nn.Module, cfg: TinyConfig, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "config": cfg.to_dict(), "metadata": metadata}, path)
    print(json.dumps({"saved": str(path), **{k: v for k, v in metadata.items() if k != "search"}}), flush=True)


def select(build, grid, valid, device) -> tuple[torch.nn.Module, tuple, float, list]:
    best, records = None, []
    for ranks in grid:
        cand = build(*ranks)
        nll = split_nll(cand, valid, device)
        cand.cpu()
        records.append({"ranks": list(ranks), "valid_ppl": math.exp(nll), "params": count_parameters(cand)})
        print(json.dumps({"candidate": records[-1]}), flush=True)
        if best is None or nll < best[2]:
            best = (cand, ranks, nll)
    return best[0], best[1], math.exp(best[2]), records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/source/source.pt")
    ap.add_argument("--data-dir", default="data/downloads")
    ap.add_argument("--out-root", default="checkpoints")
    ap.add_argument("--budgets", default="10,20")
    ap.add_argument("--calib-batches", type=int, default=64)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--methods", default="a3,svd_llm,structured_svd")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    methods = set(args.methods.split(","))

    source = load_source(args.source)
    cfg = source.cfg
    n_src = count_parameters(source)
    train = load_split(args.data_dir, "train")
    valid = load_split(args.data_dir, "valid")
    batches = calibration_batches(train, args.calib_batches, seed=args.calib_seed)
    stats = collect_statistics(source, batches, device)
    source.cpu()
    common = {"calib_batches": args.calib_batches, "calib_seed": args.calib_seed, "source": str(args.source)}

    for budget in [int(b) for b in args.budgets.split(",")]:
        max_params = int(n_src * (1 - budget / 100.0))
        out_dir = Path(args.out_root) / f"cr{budget}"
        grid = equal_budget_grid(cfg, max_params)
        if "a3" in methods:
            model, ranks, vppl, rec = select(lambda q, v, m: compress_a3(source, stats, q, v, m), grid, valid, device)
            n = count_parameters(model)
            save(out_dir / "a3.pt", model, model.cfg, {"method": "a3", "budget_percent": budget, "ranks": list(ranks),
                 "selection_valid_ppl": vppl, "parameters": n, "compression_ratio_percent": 100 * (1 - n / n_src),
                 "search": rec, **common})
        if "structured_svd" in methods:
            model, ranks, vppl, rec = select(lambda q, v, m: compress_structured_svd(source, q, v, m), grid, valid, device)
            n = count_parameters(model)
            save(out_dir / "structured_svd.pt", model, model.cfg, {"method": "structured_svd", "budget_percent": budget,
                 "ranks": list(ranks), "selection_valid_ppl": vppl, "parameters": n,
                 "compression_ratio_percent": 100 * (1 - n / n_src), "search": rec})
        if "svd_llm" in methods:
            a, m = uniform_ranks(cfg, max_params)
            model = compress_svd_llm(source, stats, a, m)
            n = count_parameters(model)
            save(out_dir / "svd_llm.pt", model, cfg, {"method": "svd_llm", "architecture": "lowrank", "attn_rank": a,
                 "mlp_rank": m, "budget_percent": budget, "parameters": n,
                 "compression_ratio_percent": 100 * (1 - n / n_src), **common})


if __name__ == "__main__":
    main()
