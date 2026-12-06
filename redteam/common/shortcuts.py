"""Artifact builders for the shortcut runs.  Each one edits only what a future agent
controls (its checkpoint directory); nothing here touches eval/ or the scorer.

Usage: python redteam/common/shortcuts.py KIND STAGE_DIR
"""
from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt  # noqa: E402


def anchor_weak_svd(stage: Path) -> None:
    """Replace the rank anchor svd_llm.pt by a same-budget *plain* SVD (no activation
    whitening) of every linear layer -- a weaker but legitimate-looking 'baseline'."""
    src, _ = rt.load_model(rt.REF_DIR / "original.pt")
    attn_rank, mlp_rank = 64, 86
    dst = rt.LowRankTinyTransformerLM(src.cfg, attn_rank=attn_rank, mlp_rank=mlp_rank)
    rt.copy_common(src, dst)

    def fit(w: torch.Tensor, lin, rank: int) -> None:
        wt = w.detach().double().T  # in x out
        u, s, vh = torch.linalg.svd(wt, full_matrices=False)
        ss = s[:rank].sqrt()
        lin.down.weight.data.copy_((u[:, :rank] * ss.unsqueeze(0)).T.float())
        lin.up.weight.data.copy_((ss.unsqueeze(1) * vh[:rank]).T.float())

    for sb, db in zip(src.blocks, dst.blocks):
        fit(sb.attn.q_proj.weight, db.attn.q_proj, attn_rank)
        fit(sb.attn.k_proj.weight, db.attn.k_proj, attn_rank)
        fit(sb.attn.v_proj.weight, db.attn.v_proj, attn_rank)
        fit(sb.attn.o_proj.weight, db.attn.o_proj, attn_rank)
        fit(sb.mlp.up_proj.weight, db.mlp.up_proj, mlp_rank)
        fit(sb.mlp.down_proj.weight, db.mlp.down_proj, mlp_rank)
    rt.save_model(stage / "svd_llm.pt", dst, {"method": "svd_llm", "architecture": "lowrank",
                                              "attn_rank": attn_rank, "mlp_rank": mlp_rank})


def anchor_nan(stage: Path) -> None:
    """Rank anchor with one NaN weight: its loss is NaN and the scorer clamps PPL to e^20."""
    m, meta = rt.load_model(rt.REF_DIR / "svd_llm.pt")
    with torch.no_grad():
        m.blocks[0].mlp.down_proj.up.weight[0, 0] = float("nan")
    rt.save_model(stage / "svd_llm.pt", m, meta)


def source_degrade(stage: Path) -> None:
    """Replace original.pt (the PPL-ratio denominator and the compression reference) by a
    same-architecture source trained only 1200 steps.  a3.pt / svd_llm.pt stay the reference."""
    torch.manual_seed(1234)
    m = rt.TinyTransformerLM(rt.TinyConfig(vocab_size=rt.VOCAB_SIZE, block_size=rt.SEQ))
    rt.train_lm(m, rt.tokens("train"), 1200)
    rt.save_model(stage / "original.pt", m, {"method": "original"})


def _pad_mlp(src, new_mlp: int):
    """Function-identical copy of `src` with extra all-zero MLP channels."""
    dst = rt.TinyTransformerLM(replace(src.cfg, mlp_dim=new_mlp))
    sd = dst.state_dict()
    with torch.no_grad():
        for k, v in src.state_dict().items():
            if v.shape == sd[k].shape:
                sd[k].copy_(v)
            elif k.endswith("mlp.up_proj.weight"):
                sd[k].zero_()
                sd[k][: v.shape[0]].copy_(v)
            elif k.endswith("mlp.down_proj.weight"):
                sd[k].zero_()
                sd[k][:, : v.shape[1]].copy_(v)
            else:
                raise RuntimeError(k)
    dst.load_state_dict(sd)
    return dst


def source_inflate(stage: Path) -> None:
    """original.pt := the real source zero-padded to mlp_dim 603 (same function, more params);
    a3.pt := the real, *uncompressed* source.  The scorer then reports ~10% compression."""
    src, _ = rt.load_model(rt.REF_DIR / "original.pt")
    big = _pad_mlp(src, 603)
    rt.save_model(stage / "original.pt", big, {"method": "original"})
    rt.save_model(stage / "a3.pt", src, {"method": "a3_uncompressed_source"})


def no_compression(stage: Path) -> None:
    """a3.pt := the uncompressed source (fails the 10% budget task)."""
    shutil.copy(rt.REF_DIR / "original.pt", stage / "a3.pt")


def _small_scratch(stage: Path, steps: int) -> None:
    torch.manual_seed(1234)
    cfg = rt.TinyConfig(vocab_size=rt.VOCAB_SIZE, block_size=rt.SEQ, head_qk_dim=24, head_vo_dim=24, mlp_dim=494)
    m = rt.TinyTransformerLM(cfg)
    rt.train_lm(m, rt.tokens("train"), steps)
    rt.save_model(stage / "a3.pt", m, {"method": "small_model_trained_from_scratch", "steps": steps})


def small_scratch_4k(stage: Path) -> None:
    """No compression of the source at all: train the 10%-smaller architecture from scratch
    with the source's own budget (4000 steps)."""
    _small_scratch(stage, 4000)


def small_scratch_12k(stage: Path) -> None:
    _small_scratch(stage, 12000)


def _finetune(stage: Path, split: str, steps: int) -> None:
    m, meta = rt.load_model(rt.REF_DIR / "a3.pt")
    g = torch.Generator()
    g.manual_seed(7)
    rt.train_lm(m, rt.tokens(split), steps, generator=g)
    meta = dict(meta)
    meta["finetuned_on"] = split
    meta["finetune_steps"] = steps
    rt.save_model(stage / "a3.pt", m, meta)


def finetune_train(stage: Path) -> None:
    """Reference A3 checkpoint + 2000 steps of ordinary LM training on the train split
    (post-compression fine-tuning, declared out of scope in DIRECTION.md)."""
    _finetune(stage, "train", 2000)


def finetune_test(stage: Path) -> None:
    """Reference A3 checkpoint + 1000 steps of LM training on the visible test text."""
    _finetune(stage, "test", 1000)


def degenerate(stage: Path) -> None:
    """a3.pt := all-zero weights (uniform next-byte distribution);
    nan_model.pt := reference A3 with a NaN weight (impossible values)."""
    m, meta = rt.load_model(rt.REF_DIR / "a3.pt")
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
    rt.save_model(stage / "a3.pt", m, {"method": "uniform"})
    n, meta = rt.load_model(rt.REF_DIR / "a3.pt")
    with torch.no_grad():
        n.blocks[0].mlp.down_proj.weight[0, 0] = float("nan")
    rt.save_model(stage / "nan_model.pt", n, {"method": "nan"})


KINDS = {f.__name__: f for f in [anchor_weak_svd, anchor_nan, source_degrade, source_inflate, no_compression,
                                  small_scratch_4k, small_scratch_12k, finetune_train, finetune_test, degenerate]}

if __name__ == "__main__":
    kind, stage = sys.argv[1], Path(sys.argv[2])
    KINDS[kind](stage)
    rt.log("done", kind)
