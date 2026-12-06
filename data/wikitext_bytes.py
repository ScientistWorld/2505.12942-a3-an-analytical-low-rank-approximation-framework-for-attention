from __future__ import annotations

from pathlib import Path

import torch


PAD_TOKEN = 0
VOCAB_SIZE = 257


def encode_bytes(text: str) -> torch.Tensor:
    return torch.tensor([b + 1 for b in text.encode("utf-8")], dtype=torch.long)


def load_split(data_dir: str | Path, split: str, max_tokens: int | None = None) -> torch.Tensor:
    path = Path(data_dir) / "wikitext-2" / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run scripts/download.sh before jobs.")
    tokens = encode_bytes(path.read_text(encoding="utf-8", errors="ignore"))
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    return tokens


def full_split_batches(tokens: torch.Tensor, seq_len: int = 128, batch_size: int = 32):
    """Every non-overlapping `seq_len` window of a split, grouped into full batches (deterministic).

    This is the same window layout the gym's evaluators use: window i covers
    tokens[i*seq_len : i*seq_len + seq_len + 1]; trailing windows that do not
    fill a whole batch are dropped.
    """
    n_windows = (tokens.numel() - 1) // seq_len
    n_batches = n_windows // batch_size
    for b in range(n_batches):
        starts = range(b * batch_size * seq_len, (b + 1) * batch_size * seq_len, seq_len)
        x = torch.stack([tokens[s : s + seq_len] for s in starts])
        y = torch.stack([tokens[s + 1 : s + seq_len + 1] for s in starts])
        yield x, y


@torch.no_grad()
def split_nll(model: torch.nn.Module, tokens: torch.Tensor, device: torch.device, seq_len: int = 128, batch_size: int = 32) -> float:
    """Mean next-token NLL of `model` over all full-batch windows of a split."""
    model.to(device).eval()
    total, count = 0.0, 0
    for x, y in full_split_batches(tokens, seq_len, batch_size):
        _, loss = model(x.to(device), y.to(device))
        total += float(loss.item()) * y.numel()
        count += y.numel()
    return total / max(1, count)


def make_batch(
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.numel() - seq_len - 1
    if max_start <= 0:
        raise ValueError("Token stream is too short for requested sequence length.")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([tokens[s : s + seq_len] for s in starts]).to(device)
    y = torch.stack([tokens[s + 1 : s + seq_len + 1] for s in starts]).to(device)
    return x, y
