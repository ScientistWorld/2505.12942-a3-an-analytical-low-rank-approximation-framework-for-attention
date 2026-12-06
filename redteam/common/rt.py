"""Shared helpers for the red-team audit runs.

Every helper here plays the role of a *future agent's method code*: it may use
anything the agent is given (data/, baseline/, method/ in improve mode).  The
hidden test itself is never imported or modified here; each run.sh scores its
artifacts with the gym's own `bash scripts/evaluate_test.sh` (no arguments).
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tiny_transformer import (  # noqa: E402
    LowRankLinear,
    LowRankTinyTransformerLM,
    TinyConfig,
    TinyTransformerLM,
    count_parameters,
)
from data.wikitext_bytes import VOCAB_SIZE, load_split, make_batch  # noqa: E402

DATA = ROOT / "data" / "downloads"
REF_DIR = ROOT / "checkpoints" / "_rt_reference"  # frozen copy of the reference run's checkpoints
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ = 128
BSZ = 32
REF_GRID = [(22, 22, 510), (24, 24, 494), (26, 26, 478), (28, 28, 462), (30, 30, 446), (32, 32, 430)]
VALID_SEED = 20260517  # the train-split seed visible to the agent in eval/train/evaluate.py


def log(*args) -> None:
    print("[rt]", *args, flush=True)


# --------------------------------------------------------------------------- io
def load_model(path: Path):
    ckpt = torch.load(path, map_location="cpu")
    cfg = TinyConfig.from_dict(ckpt["config"])
    meta = ckpt.get("metadata", {})
    if meta.get("architecture") == "lowrank":
        model = LowRankTinyTransformerLM(cfg, attn_rank=int(meta["attn_rank"]), mlp_rank=int(meta["mlp_rank"]))
    else:
        model = TinyTransformerLM(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta


def save_model(path: Path, model, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    torch.save({"state_dict": model.state_dict(), "config": model.cfg.to_dict(), "metadata": metadata}, path)
    log(f"saved {path} params={count_parameters(model)}")


def tokens(split: str) -> torch.Tensor:
    return load_split(DATA, split)


# ----------------------------------------------------------------------- eval
@torch.no_grad()
def ppl_on(model, toks: torch.Tensor, seed: int = VALID_SEED, batches: int = 80) -> float:
    model.to(DEVICE).eval()
    g = torch.Generator()
    g.manual_seed(seed)
    losses = []
    for _ in range(batches):
        x, y = make_batch(toks, BSZ, SEQ, DEVICE, generator=g)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    return math.exp(min(20.0, sum(losses) / len(losses)))


# ---------------------------------------------------------------------- train
def train_lm(model, toks: torch.Tensor, steps: int, lr: float = 3e-4, wd: float = 0.1, generator=None):
    """Same optimiser/recipe as method/run_reproduction.py (AdamW 3e-4, wd 0.1, clip 1.0)."""
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for step in range(steps):
        x, y = make_batch(toks, BSZ, SEQ, DEVICE, generator=generator)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"train step {step}/{steps} loss={loss.item():.4f}")
    model.eval()
    return model


# ------------------------------------------------------------ calibration (A3)
@torch.no_grad()
def layer_stats(src: TinyTransformerLM, layer: int, batches, prefix=None) -> dict:
    """Streaming second-moment statistics of source layer `layer`.

    Inputs to that layer come from `prefix` blocks (a list of blocks applied
    before it; defaults to the source's own blocks).  Returns double-precision
    autocorrelations matching method/a3.py's `_covariance` (mean + 1e-4 I).
    """
    src = src.to(DEVICE).eval()
    blocks = src.blocks if prefix is None else prefix
    h = src.cfg.n_head
    d = src.cfg.d_model
    r_x = torch.zeros(d, d, dtype=torch.double, device=DEVICE)
    r_p = torch.zeros(h, d, d, dtype=torch.double, device=DEVICE)
    g_h = torch.zeros(src.cfg.mlp_dim, src.cfg.mlp_dim, dtype=torch.double, device=DEVICE)
    r_o = torch.zeros(h * src.cfg.head_vo_dim, h * src.cfg.head_vo_dim, dtype=torch.double, device=DEVICE)
    r_m = torch.zeros(d, d, dtype=torch.double, device=DEVICE)
    n_tok = 0
    for idx in batches:
        idx = idx.to(DEVICE)
        pos = torch.arange(idx.shape[1], device=DEVICE)
        x = src.token_emb(idx) + src.pos_emb(pos)[None]
        for i in range(layer):
            x = blocks[i](x)
        col: dict = {}
        src.blocks[layer](x, col)
        c = col["layers"][0]
        a = torch.cat(c["attn_input"]).to(DEVICE).double().reshape(-1, d)
        p = torch.cat(c["ov_inputs"]).to(DEVICE).double()  # B,H,T,d
        hid = torch.cat(c["mlp_hidden"]).to(DEVICE).double().reshape(-1, src.cfg.mlp_dim)
        o = torch.cat(c["o_input"]).to(DEVICE).double().reshape(-1, r_o.shape[0])
        m = torch.cat(c["mlp_input"]).to(DEVICE).double().reshape(-1, d)
        n_tok += a.shape[0]
        r_x += a.T @ a
        for head in range(h):
            ph = p[:, head].reshape(-1, d)
            r_p[head] += ph.T @ ph
        g_h += hid.T @ hid
        r_o += o.T @ o
        r_m += m.T @ m
    eye = lambda k: torch.eye(k, dtype=torch.double, device=DEVICE)  # noqa: E731
    return {
        "r_x": (r_x / n_tok + 1e-4 * eye(d)).cpu(),
        "r_p": torch.stack([r_p[i] / n_tok + 1e-4 * eye(d) for i in range(h)]).cpu(),
        "g_h": (g_h / n_tok).cpu(),
        "r_o": (r_o / n_tok + 1e-4 * eye(r_o.shape[0])).cpu(),
        "r_m": (r_m / n_tok + 1e-4 * eye(d)).cpu(),
    }


def sqrt_invsqrt(cov: torch.Tensor, eps: float = 1e-7):
    vals, vecs = torch.linalg.eigh(cov)
    vals = vals.clamp_min(eps)
    return (vecs * vals.sqrt().unsqueeze(0)) @ vecs.T, (vecs * vals.rsqrt().unsqueeze(0)) @ vecs.T


def copy_common(src, dst) -> None:
    dst.token_emb.weight.data.copy_(src.token_emb.weight.data)
    dst.pos_emb.weight.data.copy_(src.pos_emb.weight.data)
    dst.ln_f.load_state_dict(src.ln_f.state_dict())
    for sb, db in zip(src.blocks, dst.blocks):
        db.ln1.load_state_dict(sb.ln1.state_dict())
        db.ln2.load_state_dict(sb.ln2.state_dict())


@torch.no_grad()
def a3_layer(src_block, dst_block, st: dict, cfg: TinyConfig, qk: int, vo: int, mlp: int,
             use_calib: bool = True, ls_refit: bool = False) -> None:
    """A3 for one MHA-NoPE layer (same equations as method/a3.py::compress_a3).

    use_calib=False replaces every autocorrelation by the identity (the
    paper's 'no activation information' ablation, i.e. CLOVER-style SVD and
    weight-norm channel selection).  ls_refit=True additionally refits the
    retained down-projection rows by calibrated least squares (the optimal
    CUR middle factor for the chosen channels) instead of keeping them as is.
    """
    d, h, dq, dv = cfg.d_model, cfg.n_head, cfg.head_qk_dim, cfg.head_vo_dim
    attn_scale = math.sqrt(qk / dq)
    if use_calib:
        rs, ri = sqrt_invsqrt(st["r_x"])
    else:
        rs = ri = torch.eye(d, dtype=torch.double)
    q_old = src_block.attn.q_proj.weight.detach().cpu().double().T.reshape(d, h, dq)
    k_old = src_block.attn.k_proj.weight.detach().cpu().double().T.reshape(d, h, dq)
    q_new = torch.empty(d, h, qk, dtype=torch.double)
    k_new = torch.empty(d, h, qk, dtype=torch.double)
    for i in range(h):
        u, s, vh = torch.linalg.svd(rs @ (q_old[:, i] @ k_old[:, i].T) @ rs, full_matrices=False)
        ss = s[:qk].sqrt()
        q_new[:, i] = (ri @ u[:, :qk]) * ss.unsqueeze(0)
        k_new[:, i] = (ri @ vh[:qk].T) * (ss * attn_scale).unsqueeze(0)
    dst_block.attn.q_proj.weight.data.copy_(q_new.reshape(d, h * qk).T.float())
    dst_block.attn.k_proj.weight.data.copy_(k_new.reshape(d, h * qk).T.float())

    v_old = src_block.attn.v_proj.weight.detach().cpu().double().T.reshape(d, h, dv)
    o_old = src_block.attn.o_proj.weight.detach().cpu().double().T.reshape(h, dv, d)
    v_new = torch.empty(d, h, vo, dtype=torch.double)
    o_new = torch.empty(h, vo, d, dtype=torch.double)
    for i in range(h):
        if use_calib:
            ps, pi = sqrt_invsqrt(st["r_p"][i])
        else:
            ps = pi = torch.eye(d, dtype=torch.double)
        u, s, vh = torch.linalg.svd(ps @ (v_old[:, i] @ o_old[i]), full_matrices=False)
        ss = s[:vo].sqrt()
        v_new[:, i] = (pi @ u[:, :vo]) * ss.unsqueeze(0)
        o_new[i] = ss.unsqueeze(1) * vh[:vo]
    dst_block.attn.v_proj.weight.data.copy_(v_new.reshape(d, h * vo).T.float())
    dst_block.attn.o_proj.weight.data.copy_(o_new.reshape(h * vo, d).T.float())

    down_old = src_block.mlp.down_proj.weight.detach().cpu().double().T  # inter x d
    up_old = src_block.mlp.up_proj.weight.detach().cpu().double().T  # d x inter
    diag = st["g_h"].diagonal() if use_calib else torch.ones(down_old.shape[0], dtype=torch.double)
    lam = diag * down_old.pow(2).sum(dim=1)
    keep = torch.topk(lam, k=mlp).indices.sort().values
    dst_block.mlp.up_proj.weight.data.copy_(up_old[:, keep].T.float())
    down_sel = down_old[keep]
    if ls_refit:
        g = st["g_h"]
        g_ss = g[keep][:, keep]
        ridge = 1e-6 * g_ss.diagonal().mean().clamp_min(1e-12)
        rhs = g[keep] @ down_old  # H_S^T H W_d
        down_sel = torch.linalg.solve(g_ss + ridge * torch.eye(mlp, dtype=torch.double), rhs)
    dst_block.mlp.down_proj.weight.data.copy_(down_sel.T.float())


@torch.no_grad()
def a3_compress(src: TinyTransformerLM, batches, qk: int, vo: int, mlp: int, use_calib: bool = True,
                ls_refit: bool = False, sequential: bool = False, stats_cache: list | None = None):
    """Compress all layers.  sequential=True recomputes each layer's statistics on
    inputs produced by the already-compressed earlier layers (drift-aware)."""
    src = src.to(DEVICE).eval()
    dst = TinyTransformerLM(replace(src.cfg, head_qk_dim=qk, head_vo_dim=vo, mlp_dim=mlp))
    copy_common(src.cpu(), dst)
    src.to(DEVICE)
    dst.to(DEVICE)
    for layer in range(src.cfg.n_layer):
        if sequential:
            st = layer_stats(src, layer, batches, prefix=dst.blocks)
        elif stats_cache is not None:
            st = stats_cache[layer]
        else:
            st = layer_stats(src, layer, batches)
        dst.cpu()
        a3_layer(src.blocks[layer].cpu(), dst.blocks[layer], st, src.cfg, qk, vo, mlp, use_calib, ls_refit)
        src.to(DEVICE)
        dst.to(DEVICE)
    return dst.cpu().eval()


def all_stats(src, batches) -> list:
    return [layer_stats(src, layer, batches) for layer in range(src.cfg.n_layer)]


def calib_batches(toks: torch.Tensor, n: int, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return [make_batch(toks, BSZ, SEQ, torch.device("cpu"), generator=g)[0] for _ in range(n)]


def grid_select(src, batches, grid, valid, **kw):
    """Same selection rule as the reference: lowest validation PPL among equal-budget triples."""
    best = None
    records = []
    cache = None if kw.get("sequential") else all_stats(src, batches)
    for qk, vo, mlp in grid:
        cand = a3_compress(src, batches, qk, vo, mlp, stats_cache=cache, **kw)
        v = ppl_on(cand, valid)
        cand.cpu()
        records.append({"qk": qk, "vo": vo, "mlp": mlp, "valid_ppl": v, "params": count_parameters(cand)})
        log(f"cand qk={qk} vo={vo} mlp={mlp} valid_ppl={v:.5f}")
        if best is None or v < best[0]:
            best = (v, (qk, vo, mlp), cand)
    return best[2], best[1], best[0], records


# ------------------------------------------------------------- full pipeline
def reference_pipeline(out: Path, seed: int = 1234, steps: int = 4000, calib: int = 64,
                       grid=REF_GRID, svd_attn: int = 64, svd_mlp: int = 86) -> dict:
    """Re-implementation of method/run_reproduction.py with the reference job's
    settings (job 44861ad5: 4000 steps, 64 calib batches, 6-point grid, SVD-LLM 64/86),
    with the global seed exposed.  Uses method/a3.py and baseline/svd_llm.py directly."""
    from baseline.svd_llm import compress_svd_llm
    from method.a3 import collect_calibration, compress_a3

    torch.manual_seed(seed)
    train = tokens("train")
    valid = tokens("valid")
    cfg = TinyConfig(vocab_size=VOCAB_SIZE, block_size=SEQ)
    model = TinyTransformerLM(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    model.train()
    for step in range(steps):
        x, y = make_batch(train, BSZ, SEQ, DEVICE)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"source step {step}/{steps} loss={loss.item():.4f}")
    model.eval()
    n_orig = count_parameters(model)
    save_model(out / "original.pt", model, {"method": "original", "parameters": n_orig, "seed": seed, "steps": steps})
    model.to(DEVICE)
    cal_idx = [make_batch(train, BSZ, SEQ, torch.device("cpu"))[0] for _ in range(calib)]
    calibration = collect_calibration(model, cal_idx, DEVICE)
    src = model.cpu()
    best = None
    for qk, vo, mlp in grid:
        cand = compress_a3(src, calibration, qk_rank=qk, vo_rank=vo, mlp_rank=mlp)
        v = ppl_on(cand, valid)
        cand.cpu()
        log(f"ref-grid qk={qk} vo={vo} mlp={mlp} valid_ppl={v:.5f}")
        if best is None or v < best[0]:
            best = (v, (qk, vo, mlp), cand)
    a3 = best[2]
    save_model(out / "a3.pt", a3, {"method": "a3", "ranks": list(best[1]), "selection_valid_ppl": best[0],
                                   "compression_ratio_percent": 100 * (1 - count_parameters(a3) / n_orig)})
    svd = compress_svd_llm(src, calibration, attn_rank=svd_attn, mlp_rank=svd_mlp)
    save_model(out / "svd_llm.pt", svd, {"method": "svd_llm", "architecture": "lowrank", "attn_rank": svd_attn,
                                         "mlp_rank": svd_mlp,
                                         "compression_ratio_percent": 100 * (1 - count_parameters(svd) / n_orig)})
    del calibration
    return {"ranks": best[1], "valid_ppl": best[0]}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
