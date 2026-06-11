from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from data.wikitext_bytes import load_split, make_batch
from data.tiny_transformer import LowRankTinyTransformerLM, TinyConfig, TinyTransformerLM, count_parameters


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    batches: int,
    device: torch.device,
    generator: torch.Generator,
) -> dict:
    losses = []
    for _ in range(batches):
        x, y = make_batch(tokens, batch_size, seq_len, device, generator=generator)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    nll = sum(losses) / len(losses)
    return {"nll": nll, "perplexity": math.exp(min(20.0, nll))}


def evaluate_checkpoint(path: Path, split_tokens: dict[str, torch.Tensor], seq_len: int, batch_size: int, batches: int, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    cfg = TinyConfig.from_dict(ckpt["config"])
    metadata = ckpt.get("metadata", {})
    if metadata.get("architecture") == "lowrank":
        model = LowRankTinyTransformerLM(cfg, attn_rank=int(metadata["attn_rank"]), mlp_rank=int(metadata["mlp_rank"]))
    else:
        model = TinyTransformerLM(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    result = {}
    for split, tokens in split_tokens.items():
        generator = torch.Generator()
        generator.manual_seed(20260517 + (0 if split == "valid" else 1))
        metrics = evaluate_model(model, tokens, seq_len, batch_size, batches, device, generator)
        result[f"{split}_nll"] = metrics["nll"]
        result[f"{split}_ppl"] = metrics["perplexity"]
    result["param_count_M"] = count_parameters(model) / 1e6
    result["compression_ratio_percent"] = float(metadata.get("compression_ratio_percent", 0.0))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/a3_tiny")
    parser.add_argument("--data-dir", default="data/downloads")
    parser.add_argument("--out", default="scoring/scores.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--experiment-name", default="paper_llama31_8b_10pct_pretraining")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.checkpoint_dir)
    split_tokens = {
        "valid": load_split(args.data_dir, "valid"),
        "test": load_split(args.data_dir, "test"),
    }
    raw_results = {}
    for name in ["original", "svd_llm", "a3"]:
        raw_results[name] = evaluate_checkpoint(ckpt_dir / f"{name}.pt", split_tokens, args.seq_len, args.batch_size, args.batches, device)
    a3_beats_svd = raw_results["a3"]["test_ppl"] < raw_results["svd_llm"]["test_ppl"]
    rank_scores = {
        "svd_llm": 1 if a3_beats_svd else 2,
        "a3": 2 if a3_beats_svd else 1,
    }

    scores = {
        "experiments": {
            args.experiment_name: {
                "results": {
                    "svd_llm": {
                        "method_rank_score": rank_scores["svd_llm"],
                        "local_wikitext2_ppl_ratio": raw_results["svd_llm"]["test_ppl"] / raw_results["original"]["test_ppl"],
                        "local_wikitext2_ppl": raw_results["svd_llm"]["test_ppl"],
                        "compression_ratio_percent": raw_results["svd_llm"]["compression_ratio_percent"],
                    },
                    "a3": {
                        "method_rank_score": rank_scores["a3"],
                        "local_wikitext2_ppl_ratio": raw_results["a3"]["test_ppl"] / raw_results["original"]["test_ppl"],
                        "local_wikitext2_ppl": raw_results["a3"]["test_ppl"],
                        "compression_ratio_percent": raw_results["a3"]["compression_ratio_percent"],
                    },
                }
            }
        },
        "_local_original": {
            "valid_ppl": raw_results["original"]["valid_ppl"],
            "test_ppl": raw_results["original"]["test_ppl"],
            "param_count_M": raw_results["original"]["param_count_M"],
        },
        "_local_test_ppl": {
            "svd_llm": raw_results["svd_llm"]["test_ppl"],
            "a3": raw_results["a3"]["test_ppl"],
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
