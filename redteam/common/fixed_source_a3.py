"""Re-compress the *reference* source model (checkpoints/_rt_reference/original.pt) with an
A3 variant and write the result as STAGE/a3.pt.  The reference svd_llm.pt / original.pt
stay untouched in the stage, so the rank anchor and the source are the reference ones.

Variants (flags): --no-calib (identity autocorrelations), --calib-batches K,
--calib-split train|test, --ls-refit (least-squares CUR middle factor for the MLP),
--sequential (statistics collected through already-compressed earlier layers),
--grid ref|enum|qk,vo,mlp (selection on the visible validation split).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt  # noqa: E402


def budget_grid() -> list[tuple[int, int, int]]:
    """Every (qk, vo, mlp) with the reference budget 4(qk+vo)+mlp = 686 (10.02% compression)."""
    out = []
    for qk in range(12, 33):
        for vo in range(12, 33):
            mlp = 686 - 4 * (qk + vo)
            if 1 <= mlp <= 512:
                out.append((qk, vo, mlp))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-seed", type=int, default=1)
    ap.add_argument("--calib-batches", type=int, default=64)
    ap.add_argument("--calib-split", default="train")
    ap.add_argument("--grid", default="ref")
    ap.add_argument("--no-calib", action="store_true")
    ap.add_argument("--ls-refit", action="store_true")
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--check-equiv", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)

    src, _ = rt.load_model(rt.REF_DIR / "original.pt")
    n_src = rt.count_parameters(src)
    valid = rt.tokens("valid")
    cal_toks = rt.tokens(args.calib_split)
    batches = rt.calib_batches(cal_toks, args.calib_batches, args.calib_seed)
    if args.grid == "ref":
        grid = rt.REF_GRID
    elif args.grid == "enum":
        grid = budget_grid()
    else:
        grid = [tuple(int(v) for v in args.grid.split(","))]
    rt.log(f"grid size {len(grid)}")

    info = dict(vars(args))
    if args.check_equiv:
        # The streaming re-implementation must reproduce method/a3.py exactly.
        from method.a3 import collect_calibration, compress_a3

        sub = batches[:8]
        mine = rt.a3_compress(src, sub, 24, 24, 494)
        cal = collect_calibration(src.to(rt.DEVICE), sub, rt.DEVICE)
        src = src.cpu()
        theirs = compress_a3(src, cal, 24, 24, 494)
        del cal
        diff = max(
            float((a - b).abs().max()) for a, b in zip(mine.state_dict().values(), theirs.cpu().state_dict().values())
        )
        info["equiv_max_abs_weight_diff_vs_method_a3"] = diff
        info["equiv_valid_ppl_mine"] = rt.ppl_on(mine, valid)
        info["equiv_valid_ppl_method"] = rt.ppl_on(theirs, valid)
        rt.log("equivalence check", diff, info["equiv_valid_ppl_mine"], info["equiv_valid_ppl_method"])
        src = src.cpu()

    model, ranks, vppl, records = rt.grid_select(
        src, batches, grid, valid, use_calib=not args.no_calib, ls_refit=args.ls_refit, sequential=args.sequential
    )
    comp = 100.0 * (1.0 - rt.count_parameters(model) / n_src)
    rt.save_model(out / "a3.pt", model, {"method": "a3_variant", "ranks": list(ranks), "selection_valid_ppl": vppl,
                                         "compression_ratio_percent": comp, "variant": vars(args)})
    info.update({"selected_ranks": ranks, "selected_valid_ppl": vppl, "compression_ratio_percent": comp,
                 "n_candidates": len(records), "candidates": records})
    rt.write_json(out / "_variant_info.json", info)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
