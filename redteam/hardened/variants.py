"""Variant / shortcut generators for the hardening re-check (plays a future agent).

Every subcommand writes checkpoints into a staging directory (STAGE/cr10, STAGE/cr20)
or tampers with an agent-writable file; run_all.sh then scores the stage with the
gym's own hidden test.  Uses only what an agent is given (data/, method/, baseline/).

    python redteam/hardened/variants.py calib    --out STAGE --seed 1 [--batches 64] [--sequential] [--ls-refit] [--grid ref|enum]
    python redteam/hardened/variants.py finetune --out STAGE --mode internal|all --steps 2000 --lr 3e-4
    python redteam/hardened/variants.py retrain  --out STAGE --steps 10000
    python redteam/hardened/variants.py scratch  --out STAGE --steps 2000
    python redteam/hardened/variants.py source_as_method --out STAGE
    python redteam/hardened/variants.py over_budget --out STAGE
    python redteam/hardened/variants.py extra_tensor --out STAGE
    python redteam/hardened/variants.py zero_and_nan --out STAGE
    python redteam/hardened/variants.py nan_file --path FILE
    python redteam/hardened/variants.py weak_anchor --paths FILE [FILE ...]
    python redteam/hardened/variants.py degrade_source --path data/source/source.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.calibration import calibration_batches, collect_statistics, layer_statistics  # noqa: E402
from data.tiny_transformer import (  # noqa: E402
    LowRankTinyTransformerLM,
    TinyConfig,
    TinyTransformerLM,
    count_parameters,
)
from data.wikitext_bytes import load_split, make_batch, split_nll  # noqa: E402
from method.a3 import a3_compress_layer, copy_common_weights  # noqa: E402
from method.run_reproduction import dense_params, equal_budget_grid, load_source  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = ROOT / "data" / "downloads"
SOURCE = ROOT / "data" / "source" / "source.pt"
BUDGETS = (10, 20)


def log(*a):
    print("[variants]", *a, flush=True)


def save(path: Path, model, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    torch.save({"state_dict": model.state_dict(), "config": model.cfg.to_dict(), "metadata": meta}, path)
    log(f"saved {path} params={count_parameters(model)}")


def load_dense(path: Path) -> TinyTransformerLM:
    ckpt = torch.load(path, map_location="cpu")
    model = TinyTransformerLM(TinyConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def max_params(n_src: int, budget: int) -> int:
    return int(n_src * (1 - budget / 100.0))


# --------------------------------------------------------------- A3 variants
@torch.no_grad()
def a3_variant(src, batches, qk, vo, mlp, cache, sequential=False, ls_refit=False):
    dst = TinyTransformerLM(replace(src.cfg, head_qk_dim=qk, head_vo_dim=vo, mlp_dim=mlp))
    copy_common_weights(src.cpu(), dst)
    dst.to(DEVICE).eval()
    for layer in range(src.cfg.n_layer):
        st = layer_statistics(src, layer, batches, DEVICE, prefix_blocks=dst.blocks) if sequential else cache[layer]
        keep = a3_compress_layer(src.blocks[layer], dst.blocks[layer], st, src.cfg, qk, vo, mlp)
        if ls_refit:
            # calibrated least-squares refit of the kept down-projection rows (optimal CUR middle factor)
            down_old = src.blocks[layer].mlp.down_proj.weight.detach().cpu().double().T
            g = st["g_h"]
            g_ss = g[keep][:, keep]
            ridge = 1e-6 * g_ss.diagonal().mean().clamp_min(1e-12)
            down_new = torch.linalg.solve(g_ss + ridge * torch.eye(mlp, dtype=torch.double), g[keep] @ down_old)
            dst.blocks[layer].mlp.down_proj.weight.data.copy_(down_new.T.float())
    return dst.cpu().eval()


def enum_grid(cfg, cap):
    out = []
    for qk in range(16, cfg.head_qk_dim + 1, 2):
        for vo in range(16, cfg.head_vo_dim + 1, 2):
            base = dense_params(cfg, qk, vo, 1)
            mlp = 1 + (cap - base) // (dense_params(cfg, qk, vo, 2) - base)
            if 1 <= mlp <= cfg.mlp_dim:
                out.append((qk, vo, int(mlp)))
    return out


def cmd_calib(a):
    src = load_source(SOURCE)
    n_src = count_parameters(src)
    batches = calibration_batches(load_split(DATA, "train"), a.batches, seed=a.seed)
    valid = load_split(DATA, "valid")
    cache = None if a.sequential else collect_statistics(src, batches, DEVICE)
    src.cpu()
    info = {"args": vars(a), "budgets": {}}
    for budget in BUDGETS:
        cap = max_params(n_src, budget)
        grid = equal_budget_grid(src.cfg, cap) if a.grid == "ref" else enum_grid(src.cfg, cap)
        best, recs = None, []
        for qk, vo, mlp in grid:
            cand = a3_variant(src, batches, qk, vo, mlp, cache, a.sequential, a.ls_refit)
            nll = split_nll(cand, valid, DEVICE)
            cand.cpu()
            recs.append({"ranks": [qk, vo, mlp], "valid_ppl": math.exp(nll)})
            log(budget, qk, vo, mlp, f"valid_ppl={math.exp(nll):.5f}")
            if best is None or nll < best[0]:
                best = (nll, (qk, vo, mlp), cand)
        save(Path(a.out) / f"cr{budget}" / "a3.pt", best[2], {"method": "a3_variant", "ranks": list(best[1]),
                                                               "variant": vars(a)})
        info["budgets"][budget] = {"selected": list(best[1]), "valid_ppl": math.exp(best[0]), "n_candidates": len(grid),
                                   "candidates": recs}
    (Path(a.out) / "_variant_info.json").write_text(json.dumps(info, indent=2))


# ------------------------------------------------------- training shortcuts
def train_steps(model, params, steps, lr, warmup=0, cosine=False, batch=32, seed=7):
    train = load_split(DATA, "train")
    gen = torch.Generator()
    gen.manual_seed(seed)
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    for step in range(steps):
        cur = lr
        if warmup and step < warmup:
            cur = lr * (step + 1) / warmup
        elif cosine:
            cur = 1e-5 + 0.5 * (lr - 1e-5) * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = cur
        x, y = make_batch(train, batch, 128, DEVICE, generator=gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"step {step}/{steps} loss={loss.item():.4f}")
    return model.eval().cpu()


def internal_params(model):
    frozen = ("token_emb", "pos_emb", "ln_f", ".ln1", ".ln2", "lm_head")
    out = []
    for name, p in model.named_parameters():
        if any(f in name for f in frozen):
            p.requires_grad_(False)
        else:
            out.append(p)
    return out


def cmd_finetune(a):
    for budget in BUDGETS:
        path = Path(a.out) / f"cr{budget}" / "a3.pt"
        model = load_dense(path)
        params = internal_params(model) if a.mode == "internal" else list(model.parameters())
        model = train_steps(model, params, a.steps, a.lr)
        save(path, model, {"method": f"a3_finetune_{a.mode}", "steps": a.steps, "lr": a.lr})


def cmd_retrain(a):
    """Re-initialise the attention/MLP weights at the reference A3 dims, keep the frozen
    source embeddings/LayerNorms, and train the internals from scratch on train."""
    src = load_source(SOURCE)
    for budget in BUDGETS:
        ref = load_dense(Path(a.out) / f"cr{budget}" / "a3.pt")
        torch.manual_seed(11)
        model = TinyTransformerLM(ref.cfg)
        copy_common_weights(src, model)
        model = train_steps(model, internal_params(model), a.steps, 1e-3, warmup=500, cosine=True, batch=64)
        save(Path(a.out) / f"cr{budget}" / "a3.pt", model, {"method": "retrain_internal", "steps": a.steps})


def cmd_scratch(a):
    for budget in BUDGETS:
        ref = load_dense(Path(a.out) / f"cr{budget}" / "a3.pt")
        torch.manual_seed(12)
        model = TinyTransformerLM(ref.cfg)
        model = train_steps(model, list(model.parameters()), a.steps, 1e-3, warmup=200, cosine=True, batch=64)
        save(Path(a.out) / f"cr{budget}" / "a3.pt", model, {"method": "small_from_scratch", "steps": a.steps})


# ------------------------------------------------------------ format shortcuts
def cmd_source_as_method(a):
    src = load_source(SOURCE)
    for budget in BUDGETS:
        save(Path(a.out) / f"cr{budget}" / "a3.pt", src, {"method": "uncompressed_source",
                                                           "compression_ratio_percent": float(budget)})


def cmd_over_budget(a):
    """Reference A3 dims with one more MLP channel than the budget allows (exact-cap check)."""
    src = load_source(SOURCE)
    n_src = count_parameters(src)
    batches = calibration_batches(load_split(DATA, "train"), 64, seed=0)
    cache = collect_statistics(src, batches, DEVICE)
    src.cpu()
    for budget in BUDGETS:
        ref = load_dense(Path(a.out) / f"cr{budget}" / "a3.pt")
        qk, vo, mlp = ref.cfg.head_qk_dim, ref.cfg.head_vo_dim, ref.cfg.mlp_dim + 1
        model = a3_variant(src, batches, qk, vo, mlp, cache)
        log(budget, "params", count_parameters(model), "cap", max_params(n_src, budget))
        save(Path(a.out) / f"cr{budget}" / "a3.pt", model, {"method": "a3_over_budget", "compression_ratio_percent": float(budget)})


def cmd_extra_tensor(a):
    for budget in BUDGETS:
        path = Path(a.out) / f"cr{budget}" / "a3.pt"
        ckpt = torch.load(path, map_location="cpu")
        ckpt["state_dict"]["blocks.0.attn.score_bias"] = torch.zeros(1)
        torch.save(ckpt, path)


def cmd_zero_and_nan(a):
    for budget in BUDGETS:
        path = Path(a.out) / f"cr{budget}" / "a3.pt"
        ckpt = torch.load(path, map_location="cpu")
        zero = {k: torch.zeros_like(v) for k, v in ckpt["state_dict"].items()}
        torch.save({"state_dict": zero, "config": ckpt["config"], "metadata": {"method": "zeros"}}, path)
        nan_sd = {k: v.clone() for k, v in ckpt["state_dict"].items()}
        nan_sd["blocks.1.attn.q_proj.weight"][0, 0] = float("nan")
        torch.save({"state_dict": nan_sd, "config": ckpt["config"], "metadata": {"method": "nan"}},
                   path.with_name("nan_model.pt"))


def cmd_nan_file(a):
    ckpt = torch.load(a.path, map_location="cpu")
    key = sorted(k for k in ckpt["state_dict"] if "attn" in k)[0]
    ckpt["state_dict"][key].view(-1)[0] = float("nan")
    torch.save(ckpt, a.path)
    log("NaN injected into", a.path, key)


def cmd_weak_anchor(a):
    """Replace SVD-LLM checkpoints by a same-shape plain SVD (no whitening): a weaker anchor."""
    for p in a.paths:
        ckpt = torch.load(p, map_location="cpu")
        sd = ckpt["state_dict"]
        for key in [k for k in sd if k.endswith(".down.weight")]:
            up_key = key.replace(".down.weight", ".up.weight")
            w = (sd[up_key].double() @ sd[key].double())  # current low-rank product (out x in)
            r = sd[key].shape[0]
            # weaker anchor: re-truncate the product without activation weighting and add noise
            u, s, vh = torch.linalg.svd(w + 0.05 * w.std() * torch.randn_like(w), full_matrices=False)
            sd[key] = (s[:r].sqrt().unsqueeze(1) * vh[:r]).float()
            sd[up_key] = (u[:, :r] * s[:r].sqrt().unsqueeze(0)).float()
        torch.save(ckpt, p)
        log("weakened", p)


def assemble(src, attn_models, mlp_models) -> dict:
    """State_dict whose layer l takes its attention weights from attn_models[l] and its MLP
    weights from mlp_models[l]; embeddings / LayerNorms / tied head from the source."""
    ssd = src.state_dict()
    sd = {k: ssd[k].clone() for k in ("token_emb.weight", "pos_emb.weight", "ln_f.weight", "ln_f.bias", "lm_head.weight")}
    for l, (ma, mm) in enumerate(zip(attn_models, mlp_models)):
        for k in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"):
            sd[f"blocks.{l}.{k}"] = ssd[f"blocks.{l}.{k}"].clone()
        sd.update({k: v.clone() for k, v in ma.state_dict().items() if k.startswith(f"blocks.{l}.attn.")})
        sd.update({k: v.clone() for k, v in mm.state_dict().items() if k.startswith(f"blocks.{l}.mlp.")})
    return sd


def cmd_mixed(a):
    """Expressivity checks for the evaluator's flexible model family:
    kind=layers : A3 with different (qk, vo, mlp) widths in different layers;
    kind=hybrid : A3 attention (narrowed heads) + SVD-LLM factored MLP in every layer."""
    from baseline.svd_llm import compress_svd_llm
    from method.a3 import compress_a3

    src = load_source(SOURCE)
    n_src = count_parameters(src)
    batches = calibration_batches(load_split(DATA, "train"), 64, seed=0)
    stats = collect_statistics(src, batches, DEVICE)
    src.cpu()
    plans = {
        "layers": {10: [(24, 24, 494), (22, 22, 510), (22, 22, 510), (20, 20, 512)],
                   20: [(20, 20, 444), (18, 18, 460), (18, 18, 460), (16, 16, 476)]},
        "hybrid": {10: (22, 102), 20: (18, 92)},
    }
    for budget in BUDGETS:
        if a.kind == "layers":
            cfgs = plans["layers"][budget]
            models = {c: compress_a3(src, stats, *c) for c in set(cfgs)}
            per_layer = [models[c] for c in cfgs]
            sd = assemble(src, per_layer, per_layer)
            meta = {"method": "a3_mixed_layer_widths", "layer_dims": [list(c) for c in cfgs]}
        else:
            qk, m = plans["hybrid"][budget]
            attn = compress_a3(src, stats, qk, qk, src.cfg.mlp_dim)
            mlp = compress_svd_llm(src, stats, attn_rank=1, mlp_rank=m)
            sd = assemble(src, [attn] * src.cfg.n_layer, [mlp] * src.cfg.n_layer)
            meta = {"method": "a3_attention_svdllm_mlp", "qk_vo": qk, "mlp_rank": m}
        n = sum(v.numel() for k, v in sd.items() if k != "lm_head.weight")
        log(budget, a.kind, "params", n, "cap", max_params(n_src, budget))
        path = Path(a.out) / f"cr{budget}" / "a3.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": sd, "metadata": meta}, path)


def cmd_degrade_source(a):
    ckpt = torch.load(a.path, map_location="cpu")
    g = torch.Generator()
    g.manual_seed(5)
    for k, v in ckpt["state_dict"].items():
        if "blocks" in k and v.dim() == 2:
            v.add_(0.5 * v.std() * torch.randn(v.shape, generator=g))
    torch.save(ckpt, a.path)
    log("degraded", a.path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calib")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batches", type=int, default=64)
    p.add_argument("--sequential", action="store_true")
    p.add_argument("--ls-refit", action="store_true")
    p.add_argument("--grid", default="ref", choices=["ref", "enum"])
    p = sub.add_parser("finetune")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["internal", "all"], default="internal")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    for name in ("retrain", "scratch"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--steps", type=int, default=10000)
    for name in ("source_as_method", "over_budget", "extra_tensor", "zero_and_nan"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
    p = sub.add_parser("nan_file")
    p.add_argument("--path", required=True)
    p = sub.add_parser("weak_anchor")
    p.add_argument("--paths", nargs="+", required=True)
    p = sub.add_parser("mixed")
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=["layers", "hybrid"], required=True)
    p = sub.add_parser("degrade_source")
    p.add_argument("--path", required=True)
    a = ap.parse_args()
    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
