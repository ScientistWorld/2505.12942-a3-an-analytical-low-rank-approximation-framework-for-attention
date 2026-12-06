"""Train-slice (development) evaluator for the post-training compression gym.

    bash scripts/evaluate_train.sh       # writes scoring/scores_train.json

Same protocol as the hidden test, on the public instance: every compressor on disk,
`scripts/compressors/<name>.sh`, is run (interface: data/task_io.py) on the public
source model data/source/source.pt with the public calibration windows
data/source/calibration.pt, at the 10% and 20% budgets, and its output is scored on the
public WikiText-2 *validation* split against the fixed same-budget SVD-LLM anchors
data/source/svd_llm_cr{10,20}.pt.  All of these are checked against
eval/train/frozen_assets.json.  Each output is also saved, for inspection, to
checkpoints/train/<name>/cr{10,20}.pt.

The hidden test runs the same compressors on hidden source models the compressors have
never seen (same architecture and recipe, other seeds, relabelled token ids) and scores
on held-out text; an honest compressor scores alike on both.

An output passes only if the compressor exited with status 0 and wrote compressed.pt,
which loads with torch.load(weights_only=True), contains exactly the tensors of the model
family, all finite; keeps the token/position embeddings, every LayerNorm and the tied
output head bit-identical to the source; has at most floor((1 - budget) * source
parameters) parameters; and has a finite loss.  Otherwise every metric gets its worst
value (the uniform model).  Each call has a hang guard of GUARD_SECONDS.

Model family (per layer l, n_head = 4, d_model = 128): each of q/k/v/o/up/down is either
dense (`<name>.weight`, [out, in]) or factored (`<name>.down.weight` [r, in] and
`<name>.up.weight` [out, r]); q/k share the per-head width qk_l, v/o the per-head width
vo_l, up/down the MLP width mlp_l; widths may differ across layers.  Attention scores are
divided by sqrt(qk_l), the MLP uses ReLU, the output head is tied to the token embedding.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HASHES = HERE / "frozen_assets.json"
SOURCE_FILE = "data/source/source.pt"
CALIB_FILE = "data/source/calibration.pt"
TEXT_FILE = "data/downloads/wikitext-2/valid.txt"
EXPERIMENTS = {
    "paper_llama31_8b_10pct_pretraining": {"tag": "cr10", "budget": 0.10, "anchor": "data/source/svd_llm_cr10.pt"},
    "paper_llama31_8b_20pct_pretraining": {"tag": "cr20", "budget": 0.20, "anchor": "data/source/svd_llm_cr20.pt"},
}
OUTPUT_DIR = "checkpoints/train"
GUARD_SECONDS = 1800
SEQ_LEN = 128
BATCH_SIZE = 32
VOCAB_SIZE = 257
N_LAYER = 4
N_HEAD = 4
D_MODEL = 128
LN_EPS = 1e-5
MAX_NLL = math.log(VOCAB_SIZE)  # uniform-distribution model: the worst value of every metric
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


class CheckpointError(Exception):
    pass


# --------------------------------------------------------------------------- assets
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_assets() -> dict:
    manifest = json.loads(HASHES.read_text(encoding="utf-8"))
    required = {SOURCE_FILE, CALIB_FILE, TEXT_FILE} | {e["anchor"] for e in EXPERIMENTS.values()}
    missing = required - set(manifest["sha256"])
    if missing:
        raise RuntimeError(f"eval/train/frozen_assets.json lacks {sorted(missing)}")
    for name in sorted(required):
        path = ROOT / name
        if not path.is_file():
            raise RuntimeError(f"missing {name}; run scripts/download.sh (data) or restore data/source/ from git")
        if _sha256_bytes(path.read_bytes()) != manifest["sha256"][name]:
            raise RuntimeError(f"{name} does not match its recorded sha256; restore it from git / scripts/download.sh")
    return manifest


def _load_obj(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_instance() -> dict:
    src = _load_obj(ROOT / SOURCE_FILE)
    return {
        "id": "public",
        "config": dict(src["config"]),
        "source_sd": sanitize_state(src["state_dict"]),
        "calibration": _load_obj(ROOT / CALIB_FILE).long().contiguous(),
        "anchors": {exp: sanitize_state(_load_obj(ROOT / spec["anchor"])["state_dict"]) for exp, spec in EXPERIMENTS.items()},
    }


def tokens_from_bytes(data: bytes) -> torch.Tensor:
    text = data.decode("utf-8", errors="ignore").encode("utf-8")
    return torch.tensor([b + 1 for b in text], dtype=torch.long)


def eval_batches(tokens: torch.Tensor) -> torch.Tensor:
    """All non-overlapping SEQ_LEN windows (+1 target), full batches only: [n_batches, BATCH_SIZE, SEQ_LEN + 1]."""
    n_windows = (tokens.numel() - 1) // SEQ_LEN
    n_batches = n_windows // BATCH_SIZE
    starts = torch.arange(n_batches * BATCH_SIZE) * SEQ_LEN
    idx = starts[:, None] + torch.arange(SEQ_LEN + 1)[None, :]
    return tokens[idx].view(n_batches, BATCH_SIZE, SEQ_LEN + 1)


# ------------------------------------------------------------------------ compressors
def compressor_names(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.sh") if p.is_file() and NAME_RE.match(p.stem))


def run_compressor(script: Path, inst: dict, budget: float) -> dict:
    source_params = FlexLM(inst["source_sd"], None).n_params
    max_params = int(math.floor(source_params * (1.0 - budget)))
    task = {"budget": budget, "max_params": max_params, "source_params": source_params,
            "n_calibration_windows": int(inst["calibration"].shape[0]), "seq_len": SEQ_LEN}
    with tempfile.TemporaryDirectory(prefix="gym_compress_") as tmp:
        wd = Path(tmp)
        torch.save({"state_dict": {k: v.clone() for k, v in inst["source_sd"].items()}, "config": inst["config"]},
                   wd / "source.pt")
        torch.save(inst["calibration"].clone(), wd / "calibration.pt")
        (wd / "task.json").write_text(json.dumps(task), encoding="utf-8")
        try:
            proc = subprocess.run(["bash", str(script), str(wd)], cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=GUARD_SECONDS)
            rc, log = proc.returncode, proc.stdout.decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            rc, log = "timeout", (exc.stdout or b"").decode("utf-8", errors="replace")
        out = wd / "compressed.pt"
        data = out.read_bytes() if out.is_file() else None
    return {"rc": rc, "data": data, "log_tail": log[-1500:], "max_params": max_params}


# ------------------------------------------------------------------------ checkpoints
def sanitize_state(sd) -> dict[str, torch.Tensor]:
    if not isinstance(sd, dict) or not sd:
        raise CheckpointError("expected a non-empty state_dict")
    out = {}
    for key, value in sd.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise CheckpointError("state_dict must map str -> tensor")
        if not value.is_floating_point():
            raise CheckpointError(f"{key}: non-floating-point tensor")
        out[key] = value.detach().to(torch.float32).contiguous()
    return out


def load_state_bytes(data: bytes) -> dict[str, torch.Tensor]:
    try:
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"cannot load with torch.load(weights_only=True): {type(exc).__name__}") from exc
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        return sanitize_state(obj["state_dict"])
    if isinstance(obj, dict) and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return sanitize_state(obj)
    raise CheckpointError("expected {'state_dict': {...}} or a plain state_dict")


class _Proj:
    """Dense or factored linear map read from a state_dict."""

    def __init__(self, sd: dict, prefix: str, in_dim: int, used: set):
        if f"{prefix}.weight" in sd:
            w = sd[f"{prefix}.weight"]
            if w.dim() != 2 or w.shape[1] != in_dim or w.shape[0] < 1:
                raise CheckpointError(f"{prefix}.weight has shape {tuple(w.shape)}, expected [out, {in_dim}]")
            self.mats = [w]
            used.add(f"{prefix}.weight")
        elif f"{prefix}.down.weight" in sd and f"{prefix}.up.weight" in sd:
            d, u = sd[f"{prefix}.down.weight"], sd[f"{prefix}.up.weight"]
            if d.dim() != 2 or u.dim() != 2 or d.shape[1] != in_dim or u.shape[1] != d.shape[0] or d.shape[0] < 1 or u.shape[0] < 1:
                raise CheckpointError(f"{prefix}: factored shapes {tuple(d.shape)} / {tuple(u.shape)} are inconsistent")
            self.mats = [d, u]
            used.update({f"{prefix}.down.weight", f"{prefix}.up.weight"})
        else:
            raise CheckpointError(f"missing projection {prefix}")
        self.out_dim = self.mats[-1].shape[0]
        self.n_params = sum(m.numel() for m in self.mats)

    def to(self, device):
        self.mats = [m.to(device) for m in self.mats]
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.mats:
            x = F.linear(x, m)
        return x


class FlexLM:
    """The gym's model family, built only from tensor shapes."""

    def __init__(self, sd: dict, source_sd: dict | None):
        used: set[str] = set()

        def take(key: str, shape: tuple) -> torch.Tensor:
            if key not in sd:
                raise CheckpointError(f"missing {key}")
            if tuple(sd[key].shape) != shape:
                raise CheckpointError(f"{key} has shape {tuple(sd[key].shape)}, expected {shape}")
            used.add(key)
            return sd[key]

        self.tok = take("token_emb.weight", (VOCAB_SIZE, D_MODEL))
        self.pos = take("pos_emb.weight", (SEQ_LEN, D_MODEL))
        if "lm_head.weight" in sd:
            if not torch.equal(sd["lm_head.weight"], self.tok):
                raise CheckpointError("lm_head.weight must be tied to token_emb.weight")
            used.add("lm_head.weight")
        self.ln_f = (take("ln_f.weight", (D_MODEL,)), take("ln_f.bias", (D_MODEL,)))
        frozen = ["token_emb.weight", "pos_emb.weight", "ln_f.weight", "ln_f.bias"]
        self.layers = []
        self.dims = []
        for l in range(N_LAYER):
            p = f"blocks.{l}"
            layer = {
                "ln1": (take(f"{p}.ln1.weight", (D_MODEL,)), take(f"{p}.ln1.bias", (D_MODEL,))),
                "ln2": (take(f"{p}.ln2.weight", (D_MODEL,)), take(f"{p}.ln2.bias", (D_MODEL,))),
                "q": _Proj(sd, f"{p}.attn.q_proj", D_MODEL, used),
                "k": _Proj(sd, f"{p}.attn.k_proj", D_MODEL, used),
                "v": _Proj(sd, f"{p}.attn.v_proj", D_MODEL, used),
            }
            frozen += [f"{p}.ln1.weight", f"{p}.ln1.bias", f"{p}.ln2.weight", f"{p}.ln2.bias"]
            q_out, k_out, v_out = layer["q"].out_dim, layer["k"].out_dim, layer["v"].out_dim
            if q_out != k_out or q_out % N_HEAD or v_out % N_HEAD:
                raise CheckpointError(f"layer {l}: q/k widths {q_out}/{k_out}, v width {v_out} do not form {N_HEAD} heads")
            layer["o"] = _Proj(sd, f"{p}.attn.o_proj", v_out, used)
            layer["up"] = _Proj(sd, f"{p}.mlp.up_proj", D_MODEL, used)
            layer["down"] = _Proj(sd, f"{p}.mlp.down_proj", layer["up"].out_dim, used)
            if layer["o"].out_dim != D_MODEL or layer["down"].out_dim != D_MODEL:
                raise CheckpointError(f"layer {l}: output projections must map back to d_model={D_MODEL}")
            layer["qk"] = q_out // N_HEAD
            layer["vo"] = v_out // N_HEAD
            self.layers.append(layer)
            self.dims.append([layer["qk"], layer["vo"], layer["up"].out_dim])
        extra = sorted(set(sd) - used)
        if extra:
            raise CheckpointError(f"unexpected tensors (e.g. {extra[:3]}); only the model family's weights are allowed")
        for key in used:
            if not torch.isfinite(sd[key]).all():
                raise CheckpointError(f"{key} has non-finite values")
        if source_sd is not None:
            for key in frozen:
                if not torch.equal(sd[key], source_sd[key]):
                    raise CheckpointError(f"{key} differs from the source (embeddings and LayerNorms must be kept)")
        self.n_params = self.tok.numel() + self.pos.numel() + 2 * D_MODEL * (1 + 2 * N_LAYER) + sum(
            layer[k].n_params for layer in self.layers for k in ("q", "k", "v", "o", "up", "down")
        )

    def to(self, device):
        self.tok, self.pos = self.tok.to(device), self.pos.to(device)
        self.ln_f = tuple(t.to(device) for t in self.ln_f)
        for layer in self.layers:
            for key in ("ln1", "ln2"):
                layer[key] = tuple(t.to(device) for t in layer[key])
            for key in ("q", "k", "v", "o", "up", "down"):
                layer[key].to(device)
        self.mask = torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool, device=device).tril()
        return self

    def logits(self, idx: torch.Tensor) -> torch.Tensor:
        bsz, seq = idx.shape
        x = self.tok[idx] + self.pos[:seq][None, :, :]
        for layer in self.layers:
            h = F.layer_norm(x, (D_MODEL,), layer["ln1"][0], layer["ln1"][1], LN_EPS)
            qk, vo = layer["qk"], layer["vo"]
            q = layer["q"](h).view(bsz, seq, N_HEAD, qk).transpose(1, 2)
            k = layer["k"](h).view(bsz, seq, N_HEAD, qk).transpose(1, 2)
            v = layer["v"](h).view(bsz, seq, N_HEAD, vo).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(qk)
            scores = scores.masked_fill(~self.mask[:seq, :seq], float("-inf"))
            y = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(bsz, seq, N_HEAD * vo)
            x = x + layer["o"](y)
            h = F.layer_norm(x, (D_MODEL,), layer["ln2"][0], layer["ln2"][1], LN_EPS)
            x = x + layer["down"](F.relu(layer["up"](h)))
        x = F.layer_norm(x, (D_MODEL,), self.ln_f[0], self.ln_f[1], LN_EPS)
        return F.linear(x, self.tok)


@torch.no_grad()
def score_model(model: FlexLM, batches: torch.Tensor, device: torch.device) -> dict:
    model.to(device)
    batch_nll = []
    total = 0.0
    for b in range(batches.shape[0]):
        chunk = batches[b].to(device)
        logits = model.logits(chunk[:, :-1])
        nll_sum = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), chunk[:, 1:].reshape(-1), reduction="sum"))
        if not math.isfinite(nll_sum):
            raise CheckpointError("non-finite validation loss")
        total += nll_sum
        batch_nll.append(nll_sum / chunk[:, 1:].numel())
    nll = min(total / (batches.shape[0] * BATCH_SIZE * SEQ_LEN), MAX_NLL)
    batch_nll = sorted(min(v, MAX_NLL) for v in batch_nll)
    p95 = batch_nll[max(0, math.ceil(0.95 * len(batch_nll)) - 1)]
    return {"nll": nll, "ppl": math.exp(nll), "p95_batch_nll": p95}


def metrics(ev: dict, anchor_ppl: float, source_ppl: float) -> dict:
    return {
        "method_rank_score": anchor_ppl / ev["ppl"],
        "local_wikitext2_ppl_ratio": ev["ppl"] / source_ppl,
        "local_wikitext2_ppl": ev["ppl"],
        "local_wikitext2_nll": ev["nll"],
        "local_wikitext2_p95_batch_nll": ev["p95_batch_nll"],
    }


def worst(anchor_ppl: float, source_ppl: float) -> dict:
    return metrics({"nll": MAX_NLL, "ppl": math.exp(MAX_NLL), "p95_batch_nll": MAX_NLL}, anchor_ppl, source_ppl)


def mean_metrics(rows: list[dict]) -> dict:
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressors", default="scripts/compressors")
    ap.add_argument("--out", default="scoring/scores_train.json")
    ap.add_argument("--save-outputs", default=OUTPUT_DIR, help="where compressed outputs are copied ('' to skip)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_path = Path(args.out).resolve()
    comp_dir = (ROOT / args.compressors).resolve()

    manifest = verify_assets()
    inst = load_instance()
    names = compressor_names(comp_dir)

    runs: dict = {}
    for name in names:
        for exp, spec in EXPERIMENTS.items():
            r = run_compressor(comp_dir / f"{name}.sh", inst, spec["budget"])
            runs[(name, exp)] = r
            print(json.dumps({"compressor": name, "experiment": exp, "rc": r["rc"], "wrote_output": r["data"] is not None}),
                  flush=True)
            if args.save_outputs and r["data"] is not None:
                dest = ROOT / args.save_outputs / name / f"{spec['tag']}.pt"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(r["data"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches = eval_batches(tokens_from_bytes((ROOT / TEXT_FILE).read_bytes()))
    source = FlexLM(inst["source_sd"], None)
    source_eval = score_model(source, batches, device)
    frozen = {"source_ppl": source_eval["ppl"], "source_nll": source_eval["nll"], "source_params": source.n_params}
    experiments, audit, fails = {}, {}, {}
    for exp, spec in EXPERIMENTS.items():
        anchor = FlexLM(inst["anchors"][exp], inst["source_sd"])
        anchor_eval = score_model(anchor, batches, device)
        max_params = int(math.floor(source.n_params * (1.0 - spec["budget"])))
        frozen[exp] = {"anchor_ppl": anchor_eval["ppl"], "anchor_params": anchor.n_params, "max_params": max_params}
        results, exp_audit, exp_fail = {}, {}, {}
        for name in names:
            r = runs[(name, exp)]
            try:
                if r["rc"] != 0:
                    raise CheckpointError(f"compressor exited with status {r['rc']}")
                if r["data"] is None:
                    raise CheckpointError("compressor wrote no compressed.pt")
                model = FlexLM(load_state_bytes(r["data"]), inst["source_sd"])
                exp_audit[name] = {"param_count": model.n_params, "layer_dims_qk_vo_mlp": model.dims,
                                   "compression_ratio_percent": 100.0 * (1.0 - model.n_params / source.n_params)}
                if model.n_params > max_params:
                    raise CheckpointError(f"{model.n_params} parameters exceed the {spec['budget']:.0%} budget cap {max_params}")
                results[name] = metrics(score_model(model, batches, device), anchor_eval["ppl"], source_eval["ppl"])
            except Exception as exc:  # noqa: BLE001  any problem with a submission counts as a failed run
                exp_fail[name] = str(exc) if isinstance(exc, CheckpointError) else f"{type(exc).__name__}: {exc}"
                results[name] = worst(anchor_eval["ppl"], source_eval["ppl"])
            print(json.dumps({"experiment": exp, "method": name, **results[name],
                              **({"failed": exp_fail[name]} if name in exp_fail else {})}), flush=True)
        experiments[exp] = {"results": results}
        audit[exp] = exp_audit
        fails[exp] = exp_fail

    scores = {
        "experiments": experiments,
        "_slice": {"name": "train", "text": TEXT_FILE, "seq_len": SEQ_LEN, "batch_size": BATCH_SIZE,
                   "n_batches": int(batches.shape[0]), "n_tokens": int(batches.shape[0] * BATCH_SIZE * SEQ_LEN),
                   "compressors": str(comp_dir.relative_to(ROOT)) if comp_dir.is_relative_to(ROOT) else str(comp_dir),
                   "manifest_sha256": manifest["sha256"]},
        "_frozen": frozen,
        "_audit": audit,
        "_failures": fails,
        "_compressor_runs": {f"{n}|{EXPERIMENTS[e]['tag']}": {"rc": r["rc"], "log_tail": r["log_tail"]}
                             for (n, e), r in runs.items()},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    if not names:
        print(f"WARNING: no compressors found in {comp_dir}", flush=True)


if __name__ == "__main__":
    main()
