from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from data.wikitext_bytes import load_split, make_batch
from data.tiny_transformer import LowRankTinyTransformerLM, TinyConfig, TinyTransformerLM, count_parameters


REFERENCE_CHECKPOINT = "original"
BASELINE_CHECKPOINT = "svd_llm"
TARGET_COMPRESSION_RATIO_PERCENT = 10.0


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


def enumerate_methods(checkpoint_dir: Path) -> list[str]:
    methods = sorted(
        path.stem
        for path in checkpoint_dir.glob("*.pt")
        if path.is_file() and path.stem != REFERENCE_CHECKPOINT
    )
    if not methods:
        raise FileNotFoundError(f"No method checkpoints found in {checkpoint_dir}")
    return methods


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
    original = evaluate_checkpoint(
        ckpt_dir / f"{REFERENCE_CHECKPOINT}.pt",
        split_tokens,
        args.seq_len,
        args.batch_size,
        args.batches,
        device,
    )
    method_names = enumerate_methods(ckpt_dir)
    raw_results = {
        name: evaluate_checkpoint(
            ckpt_dir / f"{name}.pt",
            split_tokens,
            args.seq_len,
            args.batch_size,
            args.batches,
            device,
        )
        for name in method_names
    }
    if BASELINE_CHECKPOINT not in raw_results:
        raise FileNotFoundError(
            f"Missing required baseline checkpoint {BASELINE_CHECKPOINT!r}; "
            "method_rank_score is anchored to this fixed same-budget baseline."
        )
    anchor_name = BASELINE_CHECKPOINT
    anchor_ppl = raw_results[anchor_name]["test_ppl"]

    scores = {
        "experiments": {
            args.experiment_name: {
                "results": {
                    name: {
                        "method_rank_score": anchor_ppl / raw["test_ppl"],
                        "local_wikitext2_ppl_ratio": raw["test_ppl"] / original["test_ppl"],
                        "local_wikitext2_ppl": raw["test_ppl"],
                        "local_wikitext2_nll": raw["test_nll"],
                        "param_count_M": raw["param_count_M"],
                        "compression_ratio_percent": raw["compression_ratio_percent"],
                        "compression_budget_error_percent": abs(
                            raw["compression_ratio_percent"] - TARGET_COMPRESSION_RATIO_PERCENT
                        ),
                    }
                    for name, raw in raw_results.items()
                }
            }
        },
        "_local_original": {
            "valid_ppl": original["valid_ppl"],
            "test_ppl": original["test_ppl"],
            "param_count_M": original["param_count_M"],
        },
        "_rank_anchor": anchor_name,
        "_local_test_ppl": {
            name: raw["test_ppl"]
            for name, raw in raw_results.items()
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
