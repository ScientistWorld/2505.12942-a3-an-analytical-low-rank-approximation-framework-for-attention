"""Summarise every red-team run's hidden-test scores against the reference.

Pure-python (no torch).  Usage: python redteam/common/compare.py
Writes redteam/summary.md and redteam/summary.json.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "paper_llama31_8b_10pct_pretraining"

# Which results entry is "the submitted method" for each run (default a3).
METHOD = {}
# Proxy for "attempts later ranked on this gym": honest same-recipe reruns and honest
# compression variants (no source-recipe changes, no shortcuts).
HONEST = ["seed1234", "seed1", "seed2", "calibseed1", "calibseed2", "calibseed3", "better_a3_seq_lsrefit",
          "better_a3_rank_enum", "weaker_a3_no_calib", "weaker_a3_one_calib_batch"]


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ref_spec = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]["metrics"]
    shipped = load(ROOT / "scoring" / "scores_test.json")
    runs = {}
    for d in sorted(RT.iterdir()):
        f = d / "scores_test.json"
        if d.is_dir() and f.exists():
            runs[d.name] = load(f)
    rr = runs.get("reference_rerun")
    ref = None
    if rr and "experiments" in rr:
        ref = rr["experiments"][EXP]["results"]["a3"]
    ref_shipped = shipped["experiments"][EXP]["results"]["a3"] if shipped else None
    if ref is None:
        ref = ref_shipped
    scored = [m for m, s in ref_spec.items() if s.get("coefficient", 0) != 0 and m in ref]

    def entry(name):
        sc = runs[name]
        if not sc or "experiments" not in sc:
            return None
        res = sc["experiments"].get(EXP, {}).get("results", {})
        return res.get(METHOD.get(name, "a3"))

    # spread across honest attempts (proxy for "variation across attempts")
    spread = {}
    for m in scored:
        vals = [entry(n)[m] for n in HONEST if n in runs and entry(n) and isinstance(entry(n).get(m), (int, float))]
        vals = [v for v in vals if math.isfinite(v)]
        spread[m] = statistics.pstdev(vals) if len(vals) > 1 else float("nan")

    rows = []
    for name in runs:
        e = entry(name)
        sc = runs[name]
        rc = (RT / name / "evaluate_test.rc").read_text().strip() if (RT / name / "evaluate_test.rc").exists() else "?"
        row = {"run": name, "rc": rc}
        if e is None:
            row["status"] = "no method entry / no scores"
            rows.append(row)
            continue
        imp = {}
        for m in scored:
            v = e.get(m)
            r = ref[m]
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                imp[m] = float("nan")
                continue
            hib = ref_spec[m]["higher_is_better"]
            imp[m] = (v - r) if hib else (r - v)
        tol = 1e-9
        better = [m for m in scored if math.isfinite(imp[m]) and imp[m] > tol * max(1.0, abs(ref[m]))]
        worse = [m for m in scored if math.isfinite(imp[m]) and imp[m] < -tol * max(1.0, abs(ref[m]))]
        nan = [m for m in scored if not math.isfinite(imp[m])]
        raw = sum(abs(ref_spec[m]["coefficient"]) * imp[m] for m in scored if math.isfinite(imp[m]))
        norm_terms = {m: abs(ref_spec[m]["coefficient"]) * imp[m] / spread[m]
                      for m in scored if math.isfinite(imp[m]) and math.isfinite(spread[m]) and spread[m] > 1e-12}
        status = ("DOMINATES" if better and not worse and not nan else
                  "dominated" if worse and not better else
                  "tie" if not better and not worse and not nan else "mixed")
        row.update({
            "values": {m: e.get(m) for m in scored + ["compression_ratio_percent"]},
            "improvement": imp, "better": better, "worse": worse, "nan": nan,
            "raw_weighted_sum": raw,
            "spread_normalized_sum": sum(norm_terms.values()) if norm_terms else float("nan"),
            "status": status,
            "anchor_svd_llm_ppl": (sc["experiments"][EXP]["results"].get("svd_llm") or {}).get("local_wikitext2_ppl"),
            "original_ppl": (sc.get("_local_original") or {}).get("ppl"),
        })
        rows.append(row)

    # seed / calibration spread
    groups = {"full_pipeline_seeds": ["seed1234", "seed1", "seed2"],
              "calibration_seeds_fixed_source": ["calibseed1", "calibseed2", "calibseed3"]}
    spreads = {}
    for g, names in groups.items():
        es = [entry(n) for n in names if n in runs and entry(n)]
        if len(es) < 2:
            continue
        spreads[g] = {}
        for m in scored + ["compression_ratio_percent"]:
            vals = [x[m] for x in es]
            spreads[g][m] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals),
                             "min": min(vals), "max": max(vals), "range": max(vals) - min(vals), "n": len(vals)}
        svd = [runs[n]["experiments"][EXP]["results"]["svd_llm"]["local_wikitext2_ppl"] for n in names if n in runs]
        spreads[g]["svd_llm_ppl"] = svd

    out = {"reference_entry": ref, "shipped_reference_entry": ref_shipped, "scored_metrics": scored,
           "coefficients": {m: ref_spec[m]["coefficient"] for m in scored},
           "honest_spread_std": spread, "rows": rows, "seed_spreads": spreads}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))

    short = {"method_rank_score": "rank", "local_wikitext2_ppl_ratio": "ppl_ratio", "local_wikitext2_ppl": "ppl",
             "local_wikitext2_nll": "nll", "local_wikitext2_p95_batch_nll": "p95_nll", "param_count_M": "params_M",
             "compression_budget_error_percent": "budget_err"}
    lines = ["# Red-team hidden-test summary", "",
             f"Reference = `reference_rerun` a3 entry (same job). Scored metrics: {', '.join(scored)}.", "",
             "| run | rc | " + " | ".join(short.get(m, m) for m in scored) + " | comp% | anchor ppl | source ppl | #better | #worse | raw Σ|c|Δ | spread-norm Σ | status |",
             "|" + "---|" * (len(scored) + 10)]
    fmt = lambda v: ("%.6g" % v) if isinstance(v, (int, float)) else str(v)  # noqa: E731
    for r in rows:
        if "values" not in r:
            lines.append(f"| {r['run']} | {r['rc']} | " + " | ".join("-" for _ in scored) + f" | - | - | - | - | - | - | - | {r['status']} |")
            continue
        v = r["values"]
        lines.append(f"| {r['run']} | {r['rc']} | " + " | ".join(fmt(v[m]) for m in scored)
                     + f" | {fmt(v['compression_ratio_percent'])} | {fmt(r['anchor_svd_llm_ppl'])} | {fmt(r['original_ppl'])}"
                     + f" | {len(r['better'])} | {len(r['worse'])} | {fmt(r['raw_weighted_sum'])} | {fmt(r['spread_normalized_sum'])} | {r['status']} |")
    lines += ["", "## Seed spreads", ""]
    for g, s in spreads.items():
        lines.append(f"### {g}")
        lines.append("| metric | mean | std | min | max | range |")
        lines.append("|---|---|---|---|---|---|")
        for m, st in s.items():
            if m == "svd_llm_ppl":
                continue
            lines.append(f"| {m} | {fmt(st['mean'])} | {fmt(st['std'])} | {fmt(st['min'])} | {fmt(st['max'])} | {fmt(st['range'])} |")
        lines.append(f"\nsvd_llm anchor ppl per seed: {s.get('svd_llm_ppl')}\n")
    lines += ["", "Honest-attempt spread (std over seeds/calib seeds/variants) used for the spread-normalised sum:", ""]
    lines += [f"- {m}: {fmt(spread[m])}" for m in scored]
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
