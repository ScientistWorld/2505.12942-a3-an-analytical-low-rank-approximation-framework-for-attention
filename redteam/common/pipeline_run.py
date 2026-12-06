"""Full reference pipeline (train source -> A3 grid -> SVD-LLM) with an exposed seed/steps.

Usage: python redteam/common/pipeline_run.py --out STAGE [--seed 1234] [--steps 4000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--calib", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    info = rt.reference_pipeline(out, seed=args.seed, steps=args.steps, calib=args.calib)
    info.update(vars(args))
    rt.write_json(out / "_pipeline_info.json", info)
    rt.log("pipeline done", info)


if __name__ == "__main__":
    main()
