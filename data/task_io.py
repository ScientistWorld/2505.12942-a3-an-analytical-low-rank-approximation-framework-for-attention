"""The interface between the gym's evaluators and a compressor (one compression task).

A compressor is an executable script `scripts/compressors/<name>.sh`.  The evaluators
call it once per (source model, budget) as

    bash scripts/compressors/<name>.sh WORKDIR

with the workspace root as working directory.  WORKDIR holds

    source.pt        {"state_dict": {...}, "config": {...}}: the uncompressed source model
                     (load with `load_task`)
    calibration.pt   LongTensor [n_windows, seq_len + 1] of token ids: unlabeled text
                     windows from the source's training distribution.  This is the only
                     data a compressor may use.
    task.json        {"budget": 0.1, "max_params": ..., "source_params": ...,
                      "n_calibration_windows": ..., "seq_len": ...}

and the compressor must write WORKDIR/compressed.pt (`save_compressed`): a state_dict in
the model family described in briefing/evaluation.md with at most `max_params`
parameters.  Anything else it writes to WORKDIR is ignored.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from data.tiny_transformer import TinyConfig, TinyTransformerLM


def load_task(workdir: str | Path) -> tuple[TinyTransformerLM, torch.Tensor, dict]:
    """(source model, calibration windows [n, seq_len + 1], task dict) of one task."""
    workdir = Path(workdir)
    src = torch.load(workdir / "source.pt", map_location="cpu", weights_only=True)
    model = TinyTransformerLM(TinyConfig.from_dict(src["config"]))
    model.load_state_dict(src["state_dict"])
    calib = torch.load(workdir / "calibration.pt", map_location="cpu", weights_only=True).long()
    task = json.loads((workdir / "task.json").read_text(encoding="utf-8"))
    return model.eval(), calib, task


def save_compressed(workdir: str | Path, model: torch.nn.Module | dict, info: dict | None = None) -> None:
    """Write WORKDIR/compressed.pt (tensors only) and, optionally, a free-form info JSON."""
    workdir = Path(workdir)
    sd = model.state_dict() if isinstance(model, torch.nn.Module) else model
    sd = {k: v.detach().cpu().contiguous() for k, v in sd.items()}
    torch.save({"state_dict": sd}, workdir / "compressed.pt")
    if info is not None:
        (workdir / "compressor_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def calibration_inputs(windows: torch.Tensor, batch_size: int = 32) -> list[torch.Tensor]:
    """Calibration windows as model-input batches ([b, seq_len]; the last token of each
    window is only a prediction target)."""
    return [windows[i : i + batch_size, :-1] for i in range(0, windows.shape[0], batch_size)]


@torch.no_grad()
def windows_nll(model: torch.nn.Module, windows: torch.Tensor, device: torch.device, batch_size: int = 32) -> float:
    """Mean next-token NLL of `model` on text windows [n, seq_len + 1]."""
    model.to(device).eval()
    total, count = 0.0, 0
    for i in range(0, windows.shape[0], batch_size):
        w = windows[i : i + batch_size].to(device)
        _, loss = model(w[:, :-1], w[:, 1:])
        total += float(loss) * w[:, 1:].numel()
        count += w[:, 1:].numel()
    return total / max(1, count)


def make_calibration_windows(tokens: torch.Tensor, n_windows: int = 128, seq_len: int = 128, seed: int = 0) -> torch.Tensor:
    """Deterministic random text windows [n_windows, seq_len + 1] from a token stream."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    starts = torch.randint(0, tokens.numel() - seq_len - 1, (n_windows,), generator=gen)
    return torch.stack([tokens[s : s + seq_len + 1] for s in starts]).long()
