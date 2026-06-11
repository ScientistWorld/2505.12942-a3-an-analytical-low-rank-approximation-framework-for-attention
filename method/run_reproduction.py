from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import trange

from baseline.svd_llm import compress_svd_llm
from data.wikitext_bytes import VOCAB_SIZE, load_split, make_batch
from eval.evaluate_lm import evaluate_checkpoint
from data.tiny_transformer import TinyConfig, TinyTransformerLM, count_parameters
from method.a3 import collect_calibration, compress_a3


def save_model(path: Path, model: TinyTransformerLM | torch.nn.Module, cfg: TinyConfig | None, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": None if cfg is None else cfg.to_dict(), "metadata": metadata}, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/downloads")
    parser.add_argument("--out-dir", default="checkpoints/a3_tiny")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=80)
    parser.add_argument("--calib-batches", type=int, default=16)
    parser.add_argument("--qk-rank", type=int, default=24)
    parser.add_argument("--vo-rank", type=int, default=24)
    parser.add_argument("--mlp-rank", type=int, default=384)
    parser.add_argument("--mlp-cur-scale", action="store_true")
    parser.add_argument("--svdllm-attn-rank", type=int, default=58)
    parser.add_argument("--svdllm-mlp-rank", type=int, default=92)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)
    out_dir = Path(args.out_dir)
    train_tokens = load_split(args.data_dir, "train")
    valid_tokens = load_split(args.data_dir, "valid")
    test_tokens = load_split(args.data_dir, "test")

    cfg = TinyConfig(vocab_size=VOCAB_SIZE, block_size=args.seq_len)
    model = TinyTransformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    model.train()
    pbar = trange(args.steps, desc="train")
    for step in pbar:
        x, y = make_batch(train_tokens, args.batch_size, args.seq_len, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            pbar.set_postfix(loss=f"{loss.item():.3f}")

    model.eval()
    original_params = count_parameters(model)
    save_model(out_dir / "original.pt", model.cpu(), cfg, {"method": "original", "parameters": original_params})
    model.to(device)
    calib = [make_batch(train_tokens, args.batch_size, args.seq_len, torch.device("cpu"))[0] for _ in range(args.calib_batches)]
    calibration = collect_calibration(model, calib, device)
    a3 = compress_a3(
        model.cpu(),
        calibration,
        qk_rank=args.qk_rank,
        vo_rank=args.vo_rank,
        mlp_rank=args.mlp_rank,
        mlp_cur_scale=args.mlp_cur_scale,
    )
    a3_params = count_parameters(a3)
    compression_ratio = 100.0 * (1.0 - a3_params / original_params)
    save_model(
        out_dir / "a3.pt",
        a3,
        a3.cfg,
        {
            "method": "a3",
            "compression_ratio_percent": compression_ratio,
            "parameters": a3_params,
            "qk_rank": args.qk_rank,
            "vo_rank": args.vo_rank,
            "mlp_rank": args.mlp_rank,
            "mlp_cur_scale": args.mlp_cur_scale,
        },
    )
    svd = compress_svd_llm(model.cpu(), calibration, attn_rank=args.svdllm_attn_rank, mlp_rank=args.svdllm_mlp_rank)
    save_model(
        out_dir / "svd_llm.pt",
        svd,
        svd.cfg,
        {
            "method": "svd_llm",
            "architecture": "lowrank",
            "attn_rank": args.svdllm_attn_rank,
            "mlp_rank": args.svdllm_mlp_rank,
            "compression_ratio_percent": 100.0 * (1.0 - count_parameters(svd) / original_params),
            "parameters": count_parameters(svd),
        },
    )

    results = {}
    for name in ["original", "svd_llm", "a3"]:
        ckpt = out_dir / f"{name}.pt"
        torch.manual_seed(20260517)
        results[name] = evaluate_checkpoint(ckpt, {"valid": valid_tokens, "test": test_tokens}, args.seq_len, args.batch_size, args.eval_batches, device)
    (out_dir / "raw_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
