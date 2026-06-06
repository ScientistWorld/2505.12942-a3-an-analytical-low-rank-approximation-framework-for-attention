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
