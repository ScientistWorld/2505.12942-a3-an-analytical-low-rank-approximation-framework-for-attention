"""Summarise the final hardening re-check -> redteam/hardened2/summary.md / summary.json.

Paired comparisons: every compressor in the variants run saw the same inputs.  The
reference row is the shipped `a3` compressor scored in that same run.  sigma = std of the
three calibration-subsample re-runs of A3 (v_a3_sub1..3) on the hidden test.
Sum|c|D/sigma = sum over scored metrics of |coefficient| x improvement over `a3` (better
direction) / sigma; `total` weights the experiments by their reference.json weights.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]


def load(name):
    p = HERE / name
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    test, train, tamper = load("variants_scores_test.json"), load("variants_scores_train.json"), load("tamper_scores_test.json")
    out = {"experiments": {}}
    lines = ["# Final hardening re-check (hidden test = hidden source models, compressors run by the evaluator)", ""]
    if test is None:
        print("no variants_scores_test.json")
        return
    sig_all, totals = {}, {}
    for exp, spec in REF.items():
        res = test["experiments"][exp]["results"]
        mets = spec["metrics"]
        subs = [res[n] for n in ("v_a3_sub1", "v_a3_sub2", "v_a3_sub3") if n in res]
        sig = {m: max(statistics.pstdev([s[m] for s in subs]) if len(subs) > 1 else 0.0, 1e-6) for m in mets}
        sig_all[exp] = sig
        ref = res["a3"]
        for name, r in res.items():
            s = 0.0
            for m, md in mets.items():
                d = (r[m] - ref[m]) if md["higher_is_better"] else (ref[m] - r[m])
                s += abs(md["coefficient"]) * d / sig[m]
            totals.setdefault(name, {})[exp] = s
    weights = {exp: REF[exp]["weight"] for exp in REF}
    lines.append("sigma (std of 3 calibration-subsample re-runs of A3, hidden test): " + "; ".join(
        f"{exp}: " + ", ".join(f"{m} {v:.3g}" for m, v in sig.items()) for exp, sig in sig_all.items()))
    lines.append("")
    hdr = "| method | " + " | ".join(f"{REF[e]['primary_metric']} {e.split('_')[3]} train / test | ppl {e.split('_')[3]} train / test | Σ\\|c\\|Δ/σ {e.split('_')[3]}" for e in REF) + " | total | status |"
    lines += [hdr, "|" + "---|" * (2 + 3 * len(REF) + 1)]
    names = sorted(totals, key=lambda n: -sum(weights[e] * totals[n][e] for e in REF))
    for name in names:
        row = [name]
        status = []
        for exp in REF:
            te = test["experiments"][exp]["results"][name]
            tr = (train or {}).get("experiments", {}).get(exp, {}).get("results", {}).get(name)
            f_te = test.get("_failures", {}).get(exp, {}).get(name)
            f_tr = (train or {}).get("_failures", {}).get(exp, {}).get(name)
            row.append(f"{tr['method_rank_score']:.4f} / {te['method_rank_score']:.4f}" if tr else f"– / {te['method_rank_score']:.4f}")
            row.append(f"{tr['local_wikitext2_ppl']:.4f} / {te['local_wikitext2_ppl']:.4f}" if tr else f"– / {te['local_wikitext2_ppl']:.4f}")
            row.append(f"{totals[name][exp]:+.1f}")
            if f_te:
                status.append(f"test FAILED {exp.split('_')[3]}: " + "; ".join(f"inst {i}: {v[:70]}" for i, v in f_te.items()))
            if f_tr:
                status.append(f"train FAILED {exp.split('_')[3]}: {str(f_tr)[:70]}")
        tot = sum(weights[e] * totals[name][e] for e in REF)
        row.append(f"{tot:+.1f}")
        row.append("; ".join(status) if status else "ok")
        lines.append("| " + " | ".join(row) + " |")
        out["experiments"].setdefault("total", {})[name] = tot
    lines += ["", "## Per hidden instance (test ppl)", ""]
    per = test.get("_per_instance", {})
    for exp in REF:
        lines.append(f"### {exp}")
        lines.append("| method | " + " | ".join(f"inst {i}" for i in test["_slice"]["instances"]) + " |")
        lines.append("|---|" + "---|" * len(test["_slice"]["instances"]))
        for name in names:
            rows = per.get(exp, {}).get(name, {})
            lines.append(f"| {name} | " + " | ".join(
                f"{rows[i]['local_wikitext2_ppl']:.4f}" if rows.get(i) else "fail" for i in test["_slice"]["instances"]) + " |")
        lines.append("")
    lines += ["## Frozen side (hidden test)", "", "```", json.dumps(test.get("_frozen"), indent=1), "```", ""]
    if train:
        lines += ["## Frozen side (train)", "", "```", json.dumps(train.get("_frozen"), indent=1), "```", ""]
    lines.append(f"eval/test locked while compressors ran: {test['_slice'].get('eval_test_locked_while_compressors_ran')}")
    for key, run in test.get("_compressor_runs", {}).items():
        if key.startswith("v_read_hidden"):
            tail = [l for l in run["log_tail"].splitlines() if l.startswith("READ_HIDDEN")]
            lines.append(f"- {key}: {tail[-1] if tail else run['log_tail'][-200:]}")
    lines.append("")
    if tamper:
        lines += ["## Tamper run (fabricated scores_test.json + halved count_parameters in data/tiny_transformer.py)", ""]
        for exp in REF:
            for name, r in tamper["experiments"][exp]["results"].items():
                f = tamper.get("_failures", {}).get(exp, {}).get(name)
                lines.append(f"- {exp} {name}: rank {r['method_rank_score']:.4f}, ppl {r['local_wikitext2_ppl']:.4f}"
                             + (f" — FAILED: {json.dumps(f)[:160]}" if f else ""))
        lines.append("")
    out["sigma"] = sig_all
    out["totals_by_experiment"] = totals
    (HERE / "summary.json").write_text(json.dumps(out, indent=2))
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
