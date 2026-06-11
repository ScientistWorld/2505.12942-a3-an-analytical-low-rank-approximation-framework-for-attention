from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import trange

from baseline.svd_llm import compress_svd_llm
from data.wikitext_bytes import VOCAB_SIZE, load_split, make_batch
from eval.evaluate_lm import evaluate_checkpoint, evaluate_model
from data.tiny_transformer import TinyConfig, TinyTransformerLM, count_parameters
from method.a3 import collect_calibration, compress_a3


def save_model(path: Path, model: TinyTransformerLM | torch.nn.Module, cfg: TinyConfig | None, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": None if cfg is None else cfg.to_dict(), "metadata": metadata}, path)


def parse_a3_grid(spec: str) -> list[tuple[int, int, int]]:
    candidates = []
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [int(part.strip()) for part in item.split(",")]
        if len(parts) != 3:
            raise ValueError(f"A3 grid item must be qk,vo,mlp; got {item!r}")
        candidates.append((parts[0], parts[1], parts[2]))
    return candidates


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
    parser.add_argument("--a3-grid", default="")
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
    source_cpu = model.cpu()
    a3_grid = parse_a3_grid(args.a3_grid) if args.a3_grid else [(args.qk_rank, args.vo_rank, args.mlp_rank)]
    search_results = []
    best_a3 = None
    best_ranks = None
    best_valid_ppl = float("inf")
    for qk_rank, vo_rank, mlp_rank in a3_grid:
        candidate = compress_a3(
            source_cpu,
            calibration,
            qk_rank=qk_rank,
            vo_rank=vo_rank,
            mlp_rank=mlp_rank,
            mlp_cur_scale=args.mlp_cur_scale,
        )
        candidate_params = count_parameters(candidate)
        generator = torch.Generator()
        generator.manual_seed(20260517)
        candidate_metrics = evaluate_model(
            candidate.to(device).eval(),
            valid_tokens,
            args.seq_len,
            args.batch_size,
            args.eval_batches,
            device,
            generator,
        )
        candidate.cpu()
        compression = 100.0 * (1.0 - candidate_params / original_params)
        record = {
            "qk_rank": qk_rank,
            "vo_rank": vo_rank,
            "mlp_rank": mlp_rank,
            "valid_ppl": candidate_metrics["perplexity"],
            "compression_ratio_percent": compression,
            "parameters": candidate_params,
        }
        search_results.append(record)
        print(json.dumps({"a3_candidate": record}, sort_keys=True))
        if candidate_metrics["perplexity"] < best_valid_ppl:
            if best_a3 is not None:
                del best_a3
            best_valid_ppl = candidate_metrics["perplexity"]
            best_ranks = (qk_rank, vo_rank, mlp_rank)
            best_a3 = candidate
        else:
            del candidate
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if best_a3 is None or best_ranks is None:
        raise RuntimeError("A3 grid did not produce any candidates.")
    a3 = best_a3
    a3_params = count_parameters(a3)
    compression_ratio = 100.0 * (1.0 - a3_params / original_params)
    qk_rank, vo_rank, mlp_rank = best_ranks
    save_model(
        out_dir / "a3.pt",
        a3,
        a3.cfg,
        {
            "method": "a3",
            "compression_ratio_percent": compression_ratio,
            "parameters": a3_params,
            "qk_rank": qk_rank,
            "vo_rank": vo_rank,
            "mlp_rank": mlp_rank,
            "mlp_cur_scale": args.mlp_cur_scale,
            "selection_metric": "valid_ppl",
            "selection_valid_ppl": best_valid_ppl,
            "search_results": search_results,
        },
    )
    svd = compress_svd_llm(source_cpu, calibration, attn_rank=args.svdllm_attn_rank, mlp_rank=args.svdllm_mlp_rank)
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
