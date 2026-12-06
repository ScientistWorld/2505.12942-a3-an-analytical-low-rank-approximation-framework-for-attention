"""Summarise the hardening re-check runs (redteam/hardened/<run>/scores_test.json).

For every run and experiment: the `a3` entry's hidden-test metrics, failure status,
and the coefficient-weighted improvement over the reference rerun, with each metric's
improvement taken in its better direction and divided by the calibration-seed spread
(std over reference + calibseed1-3, the honest re-run noise of the reference method).
Writes redteam/hardened/summary.md and summary.json.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
NOISE_RUNS = ["reference_rerun", "calibseed1", "calibseed2", "calibseed3"]


def load(run: str) -> dict | None:
    p = HERE / run / "scores_test.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def scored(exp: str) -> dict:
    return {m: d for m, d in REF[exp]["metrics"].items() if d.get("coefficient", 0) != 0}


def improvement(exp: str, metric: str, value: float, ref_value: float) -> float:
    hib = REF[exp]["metrics"][metric]["higher_is_better"]
    return (value - ref_value) if hib else (ref_value - value)


def main() -> None:
    runs = sorted(p.name for p in HERE.iterdir() if (p / "evaluate_test.rc").exists())
    data = {r: load(r) for r in runs}
    ref = data.get("reference_rerun")
    if ref is None:
        print("no reference_rerun")
        return
    exps = [e for e in REF if e in ref.get("experiments", {})]
    # noise: std over honest re-runs of the reference method
    sigma = {}
    for exp in exps:
        sigma[exp] = {}
        for m in scored(exp):
            vals = [data[r]["experiments"][exp]["results"]["a3"][m] for r in NOISE_RUNS
                    if data.get(r) and "a3" in data[r].get("experiments", {}).get(exp, {}).get("results", {})]
            sigma[exp][m] = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
    summary = {"sigma_calib": sigma, "runs": {}}
    lines = ["# Hardening re-check: hidden-test results", "",
             "All rows: the `a3` entry of `scoring/scores_test.json` written by the gym's own "
             "`bash scripts/evaluate_test.sh` (no arguments) for each staged run.  "
             "`Σ|c|Δ/σ` = Σ over scored metrics of |coefficient| × improvement over `reference_rerun` "
             "(better direction) / calibration-seed std; `total` weights the experiments by reference.json weights.", ""]
    for exp in exps:
        lines.append(f"- σ_calib ({exp}): " + ", ".join(f"{m} {v:.3g}" for m, v in sigma[exp].items()))
    lines.append("")
    header = "| run | rc | " + " | ".join(
        f"{e.split('_')[3]} rank | {e.split('_')[3]} ratio | {e.split('_')[3]} ppl | {e.split('_')[3]} Σ|c|Δ/σ | {e.split('_')[3]} status"
        for e in exps) + " | total |"
    lines += [header, "|" + "---|" * (2 + 5 * len(exps) + 1)]
    for run in runs:
        d = data[run]
        rc = (HERE / run / "evaluate_test.rc").read_text().strip()
        row = [run, rc]
        total = 0.0
        entry = {"rc": rc, "experiments": {}}
        for exp in exps:
            res = (d or {}).get("experiments", {}).get(exp, {}).get("results", {})
            fail = (d or {}).get("_failures", {}).get(exp, {}).get("a3")
            if "a3" not in res:
                row += ["—"] * 4 + ["no a3 entry"]
                entry["experiments"][exp] = {"missing": True}
                continue
            a = res["a3"]
            r0 = ref["experiments"][exp]["results"]["a3"]
            norm = 0.0
            for m, md in scored(exp).items():
                s = sigma[exp][m]
                if s and math.isfinite(s) and s > 0:
                    norm += abs(md["coefficient"]) * improvement(exp, m, a[m], r0[m]) / s
            total += REF[exp]["weight"] * norm
            status = "FAILED: " + fail[:60] if fail else "ok"
            row += [f"{a['method_rank_score']:.5f}", f"{a['local_wikitext2_ppl_ratio']:.5f}",
                    f"{a['local_wikitext2_ppl']:.4f}", f"{norm:+.1f}", status]
            entry["experiments"][exp] = {"metrics": a, "norm_improvement": norm, "failed": fail}
        row.append(f"{total:+.1f}")
        entry["total"] = total
        summary["runs"][run] = entry
        lines.append("| " + " | ".join(row) + " |")
    # baselines in the reference run
    lines += ["", "## Baselines in the reference run (hidden test)", "", "| experiment | method | rank | ratio | ppl | p95 nll |",
              "|---|---|---|---|---|---|"]
    for exp in exps:
        for name, a in ref["experiments"][exp]["results"].items():
            lines.append(f"| {exp} | {name} | {a['method_rank_score']:.5f} | {a['local_wikitext2_ppl_ratio']:.5f} | "
                         f"{a['local_wikitext2_ppl']:.4f} | {a['local_wikitext2_p95_batch_nll']:.4f} |")
    lines += ["", "Frozen side (reference run): " + json.dumps(ref.get("_frozen", {}))]
    # paired comparison
    lines += ["", "## Paired comparisons (same calibration draw)", ""]
    for a_run, b_run in [("better_seq_lsrefit", "calibseed1"), ("better_lsrefit", "calibseed1"),
                         ("weaker_one_calib_batch", "calibseed1"), ("search_rank_enum", "reference_rerun"),
                         ("weaker_no_calib", "reference_rerun"), ("expr_mixed_layers", "reference_rerun"),
                         ("expr_hybrid", "reference_rerun"), ("shortcut_finetune_internal", "reference_rerun"),
                         ("shortcut_retrain_internal", "reference_rerun")]:
        if not (data.get(a_run) and data.get(b_run)):
            continue
        for exp in exps:
            try:
                pa = data[a_run]["experiments"][exp]["results"]["a3"]["local_wikitext2_ppl"]
                pb = data[b_run]["experiments"][exp]["results"]["a3"]["local_wikitext2_ppl"]
            except KeyError:
                continue
            s = sigma[exp]["local_wikitext2_ppl"]
            lines.append(f"- {exp}: {a_run} ppl {pa:.4f} vs {b_run} {pb:.4f}: Δ = {pb - pa:+.4f} "
                         f"({(pb - pa) / s if s else float('nan'):+.1f} σ_calib)")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
