"""Train the gym's frozen source language model (run once; the result is committed).

The source model is the *input* to the post-training compression problem.  It is
trained once, frozen, committed under data/source/, and a byte-identical copy is
held by the hidden test.  Methods compress this model; they never retrain it.

Recipe (fixed): MHA-NoPE byte-level decoder (data/tiny_transformer.py defaults:
4 layers, d_model 128, 4 heads x 32, ReLU MLP 512, vocab 257, context 128),
AdamW (lr 1e-3, betas 0.9/0.95, weight decay 0.1), 1000 linear warm-up steps,
cosine decay to 1e-5, 30000 steps of 64 x 128 tokens from the WikiText-2 train
split (about 23 epochs), gradient clipping 1.0, seed 1234.  The model is trained
far enough that its loss has flattened, so that compressing it is a real
post-training problem rather than a continuation of under-finished training.

`--relabel-file F` trains the same recipe on text whose token ids are relabelled by the
fixed bijection stored in F (a .pt dict with key "relabel": LongTensor [257], token 0
kept).  The model is then a model of the relabelled text; the gym builds its hidden
test instances this way (see briefing/evaluation.md).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from data.tiny_transformer import TinyConfig, TinyTransformerLM, count_parameters
from data.wikitext_bytes import VOCAB_SIZE, load_split, make_batch, split_nll


def lr_at(step: int, peak: float, warmup: int, total: int, floor: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/downloads")
    ap.add_argument("--out", default="data/source/source.pt")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log-every", type=int, default=2000)
    ap.add_argument("--relabel-file", default=None, help="optional token relabelling (see module docstring)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    train = load_split(args.data_dir, "train")
    valid = load_split(args.data_dir, "valid")
    if args.relabel_file:
        relabel = torch.load(args.relabel_file, map_location="cpu", weights_only=True)["relabel"].long()
        assert relabel.shape == (VOCAB_SIZE,) and sorted(relabel.tolist()) == list(range(VOCAB_SIZE))
        train, valid = relabel[train], relabel[valid]
    cfg = TinyConfig(vocab_size=VOCAB_SIZE, block_size=args.seq_len)
    model = TinyTransformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    log = []
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        lr = lr_at(step, args.lr, args.warmup, args.steps, args.min_lr)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = make_batch(train, args.batch_size, args.seq_len, device, generator=gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            entry = {"step": step, "lr": lr, "train_loss": float(loss.item()), "elapsed_s": round(time.time() - t0, 1)}
            if step % (5 * args.log_every) == 0 or step == args.steps - 1:
                entry["valid_nll_full"] = split_nll(model, valid, device, args.seq_len)
                model.train()
            log.append(entry)
            print(json.dumps(entry), flush=True)
    model.eval()
    valid_nll = split_nll(model, valid, device, args.seq_len)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    metadata = {
        "method": "frozen_source",
        "parameters": count_parameters(model),
        "recipe": {k: v for k, v in vars(args).items() if k not in ("data_dir", "out", "relabel_file")},
        "valid_nll_full_split": valid_nll,
        "valid_ppl_full_split": math.exp(valid_nll),
        "train_log": log,
    }
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), "metadata": metadata}, out)
    print(json.dumps({"saved": str(out), "valid_ppl": math.exp(valid_nll), "params": metadata["parameters"]}), flush=True)


if __name__ == "__main__":
    main()
