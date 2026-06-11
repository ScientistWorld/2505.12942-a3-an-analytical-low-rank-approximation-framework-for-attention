from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from data.tiny_transformer import (
    LowRankTinyTransformerLM,
    TinyConfig,
    TinyTransformerLM,
    count_parameters,
)
from data.wikitext_bytes import load_split, make_batch


REFERENCE_CHECKPOINT = "original"
BASELINE_CHECKPOINT = "svd_llm"
TARGET_COMPRESSION_RATIO_PERCENT = 10.0
TRAIN_DATA_SPLIT = "valid"
TRAIN_SEED = 20260517


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    batches: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    losses: list[float] = []
    for _ in range(batches):
        x, y = make_batch(tokens, batch_size, seq_len, device, generator=generator)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    nll = sum(losses) / len(losses)
    p95_nll = sorted(losses)[max(0, math.ceil(0.95 * len(losses)) - 1)]
    return {"nll": nll, "perplexity": math.exp(min(20.0, nll)), "p95_batch_nll": p95_nll}


def load_checkpoint_model(path: Path) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu")
    cfg = TinyConfig.from_dict(checkpoint["config"])
    metadata = checkpoint.get("metadata", {})
    if metadata.get("architecture") == "lowrank":
        model = LowRankTinyTransformerLM(
            cfg,
            attn_rank=int(metadata["attn_rank"]),
            mlp_rank=int(metadata["mlp_rank"]),
        )
    else:
        model = TinyTransformerLM(cfg)
    model.load_state_dict(checkpoint["state_dict"])
    return model, metadata


def evaluate_checkpoint(
    path: Path,
    tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    batches: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    model, metadata = load_checkpoint_model(path)
    model.to(device).eval()
    metrics = evaluate_model(model, tokens, seq_len, batch_size, batches, device, seed)
    return {
        "nll": metrics["nll"],
        "ppl": metrics["perplexity"],
        "p95_batch_nll": metrics["p95_batch_nll"],
        "param_count_M": count_parameters(model) / 1e6,
    }


def enumerate_methods(checkpoint_dir: Path) -> list[str]:
    method_names = sorted(
        path.stem
        for path in checkpoint_dir.glob("*.pt")
        if path.is_file() and path.stem != REFERENCE_CHECKPOINT
    )
    if not method_names:
        raise FileNotFoundError(f"No method checkpoints found in {checkpoint_dir}")
    return method_names


def baseline_relative_rank(raw_results: dict[str, dict[str, float]]) -> dict[str, int]:
    if BASELINE_CHECKPOINT not in raw_results:
        raise FileNotFoundError(
            f"Missing required baseline checkpoint {BASELINE_CHECKPOINT!r}; "
            "rank scores are anchored to this fixed baseline."
        )
    baseline_ppl = raw_results[BASELINE_CHECKPOINT]["ppl"]
    return {
        name: 2 if name != BASELINE_CHECKPOINT and raw["ppl"] < baseline_ppl else 1
        for name, raw in raw_results.items()
    }


def build_scores(
    experiment_name: str,
    checkpoint_dir: Path,
    data_dir: Path,
    seq_len: int,
    batch_size: int,
    batches: int,
    device: torch.device,
) -> dict:
    tokens = load_split(data_dir, TRAIN_DATA_SPLIT)
    reference_path = checkpoint_dir / f"{REFERENCE_CHECKPOINT}.pt"
    if not reference_path.exists():
        raise FileNotFoundError(f"Missing reference checkpoint: {reference_path}")

    reference = evaluate_checkpoint(reference_path, tokens, seq_len, batch_size, batches, device, TRAIN_SEED)
    raw_results: dict[str, dict[str, float]] = {}
    for method_name in enumerate_methods(checkpoint_dir):
        raw_results[method_name] = evaluate_checkpoint(
            checkpoint_dir / f"{method_name}.pt",
            tokens,
            seq_len,
            batch_size,
            batches,
            device,
            TRAIN_SEED,
        )

    rank_scores = baseline_relative_rank(raw_results)
    results = {
        method_name: {
            "method_rank_score": rank_scores[method_name],
            "local_wikitext2_ppl_ratio": raw["ppl"] / reference["ppl"],
            "local_wikitext2_ppl": raw["ppl"],
            "local_wikitext2_nll": raw["nll"],
            "local_wikitext2_p95_batch_nll": raw["p95_batch_nll"],
            "param_count_M": raw["param_count_M"],
            "compression_ratio_percent": 100.0 * (1.0 - raw["param_count_M"] / reference["param_count_M"]),
            "compression_budget_error_percent": abs(
                100.0 * (1.0 - raw["param_count_M"] / reference["param_count_M"])
                - TARGET_COMPRESSION_RATIO_PERCENT
            ),
        }
        for method_name, raw in raw_results.items()
    }
    return {
        "experiments": {experiment_name: {"results": results}},
        "_slice": {
            "name": "train",
            "data_split": TRAIN_DATA_SPLIT,
            "seed": TRAIN_SEED,
            "checkpoint_dir": str(checkpoint_dir.resolve()),
            "seq_len": seq_len,
            "batch_size": batch_size,
            "batches": batches,
        },
        "_local_original": {
            "ppl": reference["ppl"],
            "nll": reference["nll"],
            "param_count_M": reference["param_count_M"],
        },
        "_local_method_ppl": {name: raw["ppl"] for name, raw in raw_results.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/a3_tiny")
    parser.add_argument("--data-dir", default="data/downloads")
    parser.add_argument("--out", default="scoring/scores_train.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--experiment-name", default="paper_llama31_8b_10pct_pretraining")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    scores = build_scores(
        args.experiment_name,
        Path(args.checkpoint_dir),
        Path(args.data_dir),
        args.seq_len,
        args.batch_size,
        args.batches,
        device,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
