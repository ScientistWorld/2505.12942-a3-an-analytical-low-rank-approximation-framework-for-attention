from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyConfig:
    vocab_size: int = 257
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    head_qk_dim: int = 32
    head_vo_dim: int = 32
    mlp_dim: int = 512
    activation: str = "relu"
    dropout: float = 0.0

    @classmethod
    def from_dict(cls, data: dict) -> "TinyConfig":
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


class TinySelfAttention(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_qk_dim = cfg.head_qk_dim
        self.head_vo_dim = cfg.head_vo_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_qk_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_qk_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_vo_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_vo_dim, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, collect: dict | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_qk_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_qk_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_vo_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.head_qk_dim**0.5)
        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        if collect is not None:
            collect.setdefault("attn_input", []).append(x.detach().float().cpu())
            p = torch.einsum("bhts,bsd->bhtd", attn.detach(), x.detach())
            collect.setdefault("ov_inputs", []).append(p.float().cpu())
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.head_vo_dim)
        if collect is not None:
            collect.setdefault("o_input", []).append(y.detach().float().cpu())
        return self.o_proj(y)


class TinyMLP(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.activation = cfg.activation
        self.up_proj = nn.Linear(cfg.d_model, cfg.mlp_dim, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_dim, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return F.relu(x)
        if self.activation == "gelu":
            return F.gelu(x)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def forward(self, x: torch.Tensor, collect: dict | None = None) -> torch.Tensor:
        if collect is not None:
            collect.setdefault("mlp_input", []).append(x.detach().float().cpu())
        hidden = self._activate(self.up_proj(x))
        if collect is not None:
            collect.setdefault("mlp_hidden", []).append(hidden.detach().float().cpu())
        return self.down_proj(self.dropout(hidden))


class TinyBlock(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = TinySelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = TinyMLP(cfg)

    def forward(self, x: torch.Tensor, collect: dict | None = None) -> torch.Tensor:
        layer_collect = None if collect is None else {}
        x = x + self.attn(self.ln1(x), layer_collect)
        x = x + self.mlp(self.ln2(x), layer_collect)
        if collect is not None:
            collect.setdefault("layers", []).append(layer_collect)
        return x


class TinyTransformerLM(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([TinyBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, collect: dict | None = None):
        _, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x, collect)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class LowRankLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class LowRankSelfAttention(nn.Module):
    def __init__(self, cfg: TinyConfig, attn_rank: int):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_qk_dim = cfg.head_qk_dim
        self.head_vo_dim = cfg.head_vo_dim
        self.q_proj = LowRankLinear(cfg.d_model, cfg.n_head * cfg.head_qk_dim, attn_rank)
        self.k_proj = LowRankLinear(cfg.d_model, cfg.n_head * cfg.head_qk_dim, attn_rank)
        self.v_proj = LowRankLinear(cfg.d_model, cfg.n_head * cfg.head_vo_dim, attn_rank)
        self.o_proj = LowRankLinear(cfg.n_head * cfg.head_vo_dim, cfg.d_model, attn_rank)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_qk_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_qk_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_vo_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.head_qk_dim**0.5)
        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.head_vo_dim)
        return self.o_proj(y)


class LowRankMLP(nn.Module):
    def __init__(self, cfg: TinyConfig, mlp_rank: int):
        super().__init__()
        self.activation = cfg.activation
        self.up_proj = LowRankLinear(cfg.d_model, cfg.mlp_dim, mlp_rank)
        self.down_proj = LowRankLinear(cfg.mlp_dim, cfg.d_model, mlp_rank)
        self.dropout = nn.Dropout(cfg.dropout)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return F.relu(x)
        if self.activation == "gelu":
            return F.gelu(x)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self._activate(self.up_proj(x))
        return self.down_proj(self.dropout(hidden))


class LowRankBlock(nn.Module):
    def __init__(self, cfg: TinyConfig, attn_rank: int, mlp_rank: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = LowRankSelfAttention(cfg, attn_rank)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = LowRankMLP(cfg, mlp_rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class LowRankTinyTransformerLM(nn.Module):
    def __init__(self, cfg: TinyConfig, attn_rank: int, mlp_rank: int):
        super().__init__()
        self.cfg = cfg
        self.attn_rank = attn_rank
        self.mlp_rank = mlp_rank
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([LowRankBlock(cfg, attn_rank, mlp_rank) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
