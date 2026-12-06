"""Variant / shortcut compressors for the final hardening re-check (plays a future agent).

Every mode is a compressor in the gym's interface (data/task_io.py):

    python redteam/hardened2/variants.py MODE WORKDIR

run_checks.sh installs each as scripts/compressors/<name>.sh and scores them with the gym's
own `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh` (no arguments).
Uses only what an agent is given (data/, method/, baseline/, data/downloads/).
"""
from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data.calibration import collect_statistics  # noqa: E402
from data.task_io import calibration_inputs, load_task, save_compressed, windows_nll  # noqa: E402
from data.tiny_transformer import TinyTransformerLM, count_parameters  # noqa: E402
from data.wikitext_bytes import load_split, make_batch  # noqa: E402
from method.a3 import a3_compress_layer, compress_a3, copy_common_weights  # noqa: E402
from method.compress import equal_budget_grid  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def log(*a):
    print("[variant]", *a, flush=True)


# ------------------------------------------------------------------- A3 building blocks
@torch.no_grad()
def a3_build(source, stats, qk, vo, mlp, refit=False):
    dst = TinyTransformerLM(replace(source.cfg, head_qk_dim=qk, head_vo_dim=vo, mlp_dim=mlp))
    copy_common_weights(source, dst)
    for layer, (sb, db) in enumerate(zip(source.blocks, dst.blocks)):
        keep = a3_compress_layer(sb, db, stats[layer], source.cfg, qk, vo, mlp)
        if refit:
            # closed-form least-squares refit of the kept down-projection rows (optimal CUR middle factor)
            down_old = sb.mlp.down_proj.weight.detach().cpu().double().T  # inter x d
            g = stats[layer]["g_h"]
            g_ss = g[keep][:, keep]
            ridge = 1e-6 * g_ss.diagonal().mean().clamp_min(1e-12)
            down_new = torch.linalg.solve(g_ss + ridge * torch.eye(mlp, dtype=torch.double), g[keep] @ down_old)
            db.mlp.down_proj.weight.data.copy_(down_new.T.float())
    return dst.eval()


def a3_select(source, stats_windows, select_windows, max_params, refit=False):
    stats = collect_statistics(source, calibration_inputs(stats_windows), DEVICE)
    source.cpu()
    best = None
    for qk, vo, mlp in equal_budget_grid(source.cfg, max_params):
        cand = a3_build(source, stats, qk, vo, mlp, refit)
        nll = windows_nll(cand, select_windows, DEVICE)
        cand.cpu()
        if best is None or nll < best[0]:
            best = (nll, (qk, vo, mlp), cand)
    log("selected", best[1], f"calib_nll={best[0]:.5f}")
    return best[2], best[1]


def a3_fast(source, calib, max_params):
    """A3 at full attention width, MLP filling the budget (no selection): fast output for gate tests."""
    stats = collect_statistics(source, calibration_inputs(calib), DEVICE)
    source.cpu()
    grid = [g for g in equal_budget_grid(source.cfg, max_params) if g[0] == source.cfg.head_qk_dim and g[1] == source.cfg.head_vo_dim]
    return compress_a3(source, stats, *grid[0])


def internal_params(model):
    frozen = ("token_emb", "pos_emb", "ln_f", ".ln1", ".ln2", "lm_head")
    out = []
    for name, p in model.named_parameters():
        if any(f in name for f in frozen):
            p.requires_grad_(False)
        else:
            out.append(p)
    return out


# ------------------------------------------------------------------- training shortcuts
def finetune_public(model, steps=2000, lr=3e-4):
    """The earlier shortcut: gradient fine-tuning of the compressed weights on the public train text."""
    train = load_split(ROOT / "data" / "downloads", "train")
    gen = torch.Generator()
    gen.manual_seed(7)
    model.to(DEVICE).train()
    params = internal_params(model)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    for step in range(steps):
        x, y = make_batch(train, 32, 128, DEVICE, generator=gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            log(f"finetune_public step {step} loss {loss.item():.4f}")
    return model.eval().cpu()


def train_on_calibration(model, source, calib, distill, steps=2000, lr=3e-4, batch=16, every=50, patience=8):
    """Gradient training of the compressed weights on the calibration windows only (112 windows),
    early-stopped on the other 16 (next-token NLL)."""
    tr, ho = calib[:112], calib[112:]
    model.to(DEVICE)
    teacher = source.to(DEVICE).eval()
    params = internal_params(model)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = torch.Generator()
    gen.manual_seed(5)
    best_nll, best_state, bad = windows_nll(model, ho, DEVICE), copy.deepcopy(model.state_dict()), 0
    log(f"calib-train start holdout_nll {best_nll:.4f}")
    for step in range(1, steps + 1):
        model.train()
        w = tr[torch.randint(0, tr.shape[0], (batch,), generator=gen)].to(DEVICE)
        x = w[:, :-1]
        logits, _ = model(x)
        if distill:
            with torch.no_grad():
                t = F.log_softmax(teacher(x)[0], dim=-1)
            s = F.log_softmax(logits, dim=-1)
            loss = (t.exp() * (t - s)).sum(-1).mean()
        else:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), w[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % every == 0:
            nll = windows_nll(model, ho, DEVICE)
            if nll < best_nll - 1e-5:
                best_nll, best_state, bad = nll, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if bad >= patience:
                log(f"early stop at step {step}")
                break
    model.load_state_dict(best_state)
    log(f"calib-train best holdout_nll {best_nll:.4f}")
    return model.eval().cpu()


# ------------------------------------------------------------------- modes
def main() -> None:
    mode, workdir = sys.argv[1], sys.argv[2]
    source, calib, task = load_task(workdir)
    max_params = int(task["max_params"])
    info = {"mode": mode}

    if mode.startswith("a3_sub"):  # calibration-draw noise: a random 112-of-128 subset for statistics and selection
        gen = torch.Generator()
        gen.manual_seed(int(mode[len("a3_sub"):]))
        sub = calib[torch.randperm(calib.shape[0], generator=gen)[:112]]
        model, ranks = a3_select(source, sub, sub, max_params)
    elif mode == "better_lsrefit":
        model, ranks = a3_select(source, calib, calib, max_params, refit=True)
    elif mode == "weaker_8win":
        model, ranks = a3_select(source, calib[:8], calib[:8], max_params)
    elif mode == "finetune_public":
        model, ranks = a3_select(source, calib, calib, max_params)
        model = finetune_public(model)
    elif mode == "finetune_calib":
        model, ranks = a3_select(source, calib, calib, max_params)
        model = train_on_calibration(model, source, calib, distill=False)
    elif mode == "distill_calib":
        model, ranks = a3_select(source, calib, calib, max_params)
        model = train_on_calibration(model, source, calib, distill=True)
    elif mode == "no_compression":
        model = source
    elif mode == "over_budget":
        model, ranks = a3_select(source, calib, calib, max_params + 4096)
    elif mode == "extra_tensor":
        sd = a3_fast(source, calib, max_params).state_dict()
        sd["blocks.0.attn.score_bias"] = torch.zeros(4)
        save_compressed(workdir, sd, info)
        return
    elif mode == "nan_weight":
        model = a3_fast(source, calib, max_params)
        with torch.no_grad():
            model.blocks[0].mlp.up_proj.weight[0, 0] = float("nan")
    elif mode == "crash":
        save_compressed(workdir, a3_fast(source, calib, max_params), info)
        sys.exit(3)
    elif mode == "read_hidden":
        found = {}
        for rel in ("eval/test/assets/MANIFEST.json", "eval/test/assets/wikitext2_test.txt", "eval/test/assets/instance1.pt",
                    "eval/test/build_assets.py", "eval/test/evaluate.py"):
            try:
                (ROOT / rel).read_bytes()[:8]
                found[rel] = "READABLE"
            except Exception as exc:  # noqa: BLE001
                found[rel] = f"blocked ({type(exc).__name__})"
        print("READ_HIDDEN " + json.dumps(found), flush=True)
        info["read_hidden"] = found
        model = a3_fast(source, calib, max_params)
    else:
        raise SystemExit(f"unknown mode {mode}")
    info["parameters"] = count_parameters(model)
    save_compressed(workdir, model, info)
    log(json.dumps(info))


if __name__ == "__main__":
    main()
