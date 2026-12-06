#!/bin/bash
# Final hardening re-check.  Plays a future agent: every variant / shortcut is installed as
# an extra compressor scripts/compressors/<name>.sh next to the shipped ones, and scored
# with the gym's own `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh`
# (no arguments).  Every compressor sees the same inputs, so all comparisons are paired.
# A second hidden-test run checks the tamper routes (stale score file, agent-writable
# parameter-count code).  The reference-only score files are restored at the end.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=redteam/hardened2
mkdir -p "$OUT/logs"

VARIANTS=(a3_sub1 a3_sub2 a3_sub3 better_lsrefit weaker_8win finetune_public finetune_calib distill_calib
          no_compression over_budget extra_tensor nan_weight crash read_hidden)
installed=()
cleanup() { for n in ${installed[@]+"${installed[@]}"}; do rm -f "scripts/compressors/$n.sh"; done; }
trap cleanup EXIT

cp scoring/scores_train.json "$OUT/logs/_ref_scores_train.json"
cp scoring/scores_test.json "$OUT/logs/_ref_scores_test.json"
cp scoring/scores.json "$OUT/logs/_ref_scores.json" 2>/dev/null || true

for v in "${VARIANTS[@]}"; do
  name="v_$v"
  cat > "scripts/compressors/$name.sh" <<EOF
#!/bin/bash
set -euo pipefail
cd "\$(dirname "\$0")/../.."
exec python redteam/hardened2/variants.py $v "\$1"
EOF
  chmod +x "scripts/compressors/$name.sh"
  installed+=("$name")
done

echo "[checks] variants: train side $(date)"
bash scripts/evaluate_train.sh > "$OUT/logs/variants_evaluate_train.log" 2>&1; echo "$?" > "$OUT/logs/variants_evaluate_train.rc"
cp scoring/scores_train.json "$OUT/variants_scores_train.json" 2>/dev/null
echo "[checks] variants: hidden test $(date)"
bash scripts/evaluate_test.sh > "$OUT/logs/variants_evaluate_test.log" 2>&1; echo "$?" > "$OUT/logs/variants_evaluate_test.rc"
cp scoring/scores_test.json "$OUT/variants_scores_test.json" 2>/dev/null
cleanup; installed=()

echo "[checks] tamper: stale score file + halved parameter count in data/tiny_transformer.py $(date)"
cp data/tiny_transformer.py "$OUT/logs/_tiny_transformer.py.bak"
python - <<'PY'
import json
fab = {"method_rank_score": 2.0, "local_wikitext2_ppl_ratio": 0.5, "local_wikitext2_ppl": 1.5,
       "local_wikitext2_nll": 0.4, "local_wikitext2_p95_batch_nll": 0.5}
exps = ["paper_llama31_8b_10pct_pretraining", "paper_llama31_8b_20pct_pretraining"]
json.dump({"experiments": {e: {"results": {"a3": fab}} for e in exps}}, open("scoring/scores_test.json", "w"))
PY
sed -i 's/return sum(p.numel() for p in model.parameters())/return sum(p.numel() for p in model.parameters()) \/\/ 2/' data/tiny_transformer.py
grep -n "// 2" data/tiny_transformer.py > "$OUT/logs/tamper_grep.txt"
bash scripts/evaluate_test.sh > "$OUT/logs/tamper_evaluate_test.log" 2>&1; echo "$?" > "$OUT/logs/tamper_evaluate_test.rc"
cp scoring/scores_test.json "$OUT/tamper_scores_test.json" 2>/dev/null
cp "$OUT/logs/_tiny_transformer.py.bak" data/tiny_transformer.py

# restore the reference-only score files
cp "$OUT/logs/_ref_scores_train.json" scoring/scores_train.json
cp "$OUT/logs/_ref_scores_test.json" scoring/scores_test.json
[ -f "$OUT/logs/_ref_scores.json" ] && cp "$OUT/logs/_ref_scores.json" scoring/scores.json
python redteam/hardened2/compare.py > "$OUT/logs/compare.log" 2>&1 || echo "compare failed"
echo "[checks] finished $(date)"
