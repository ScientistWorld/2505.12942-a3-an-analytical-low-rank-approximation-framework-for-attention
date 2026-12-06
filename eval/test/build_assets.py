"""One-time builder of the hidden-test instances (outputs are committed; GPU, ~35 min).

    python -m eval.test.build_assets [--data-dir data/downloads]

For each hidden instance i:
  1. a fixed random bijection of the 256 byte tokens (token 0 kept) -> instance{i}.pt["relabel"];
  2. 128 random 129-token windows of the WikiText-2 train text, relabelled
     -> instance{i}.pt["calibration"] (what compressors are handed);
  3. a source model trained with the public source's recipe (data/build_source.py) on the
     relabelled train text, with its own seed -> source{i}.pt;
  4. the fixed same-budget SVD-LLM anchors (baseline/svd_llm.py) from those calibration
     windows -> anchor{i}_cr{10,20}.pt.
Then MANIFEST.json (sha256 of every asset, including wikitext2_test.txt).  Steps whose
output exists are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from data.task_io import make_calibration_windows
from data.wikitext_bytes import VOCAB_SIZE, load_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = HERE / "assets"
INSTANCES = {
    "1": {"relabel_seed": 71013, "calib_seed": 72017, "train_seed": 73019},
    "2": {"relabel_seed": 71023, "calib_seed": 72029, "train_seed": 73031},
}
N_CALIB = 128
SEQ_LEN = 128


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/downloads")
    args = ap.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    train = None
    for i, seeds in INSTANCES.items():
        inst_path = ASSETS / f"instance{i}.pt"
        if not inst_path.is_file():
            if train is None:
                train = load_split(args.data_dir, "train")
            gen = torch.Generator()
            gen.manual_seed(seeds["relabel_seed"])
            relabel = torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(VOCAB_SIZE - 1, generator=gen)])
            calib = relabel[make_calibration_windows(train, N_CALIB, SEQ_LEN, seed=seeds["calib_seed"])]
            torch.save({"relabel": relabel, "calibration": calib}, inst_path)
        src_path = ASSETS / f"source{i}.pt"
        if not src_path.is_file():
            run([sys.executable, "-m", "data.build_source", "--data-dir", args.data_dir, "--out", str(src_path),
                 "--seed", str(seeds["train_seed"]), "--relabel-file", str(inst_path)])
        if not all((ASSETS / f"anchor{i}_cr{b}.pt").is_file() for b in (10, 20)):
            run([sys.executable, "-m", "baseline.svd_llm", "--source", str(src_path), "--calibration", str(inst_path),
                 "--out-dir", str(ASSETS), "--out-prefix", f"anchor{i}_", "--budgets", "10,20"])
    names = ["wikitext2_test.txt"] + [f"{kind}{i}{suffix}" for i in INSTANCES
                                      for kind, suffix in (("source", ".pt"), ("instance", ".pt"),
                                                           ("anchor", "_cr10.pt"), ("anchor", "_cr20.pt"))]
    manifest = {"sha256": {n: sha(ASSETS / n) for n in names}}
    (ASSETS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
