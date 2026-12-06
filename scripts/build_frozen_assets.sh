#!/bin/bash
# One-time gym construction (already done; the outputs are committed):
#   1. train the frozen source model            -> data/source/source.pt
#   2. build the fixed same-budget SVD-LLM anchors -> data/source/svd_llm_cr{10,20}.pt
#   3. copy them into the hidden test's own asset folder and record sha256 manifests
#      (eval/test/assets/MANIFEST.json, eval/train/frozen_assets.json).
# Each step is skipped when its output already exists.  Needs a GPU for step 1 (~15 min).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/source eval/test/assets
if [ ! -f data/source/source.pt ]; then
  python -m data.build_source --data-dir data/downloads --out data/source/source.pt
fi
if [ ! -f data/source/svd_llm_cr10.pt ] || [ ! -f data/source/svd_llm_cr20.pt ]; then
  python -m baseline.svd_llm --source data/source/source.pt --data-dir data/downloads --out-dir data/source --budgets 10,20
fi
cp data/source/source.pt eval/test/assets/source.pt
cp data/source/svd_llm_cr10.pt eval/test/assets/anchor_svd_llm_cr10.pt
cp data/source/svd_llm_cr20.pt eval/test/assets/anchor_svd_llm_cr20.pt
test -f eval/test/assets/wikitext2_test.txt

python - <<'PY'
import hashlib, json
from pathlib import Path

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

test_assets = ["source.pt", "anchor_svd_llm_cr10.pt", "anchor_svd_llm_cr20.pt", "wikitext2_test.txt"]
Path("eval/test/assets/MANIFEST.json").write_text(json.dumps(
    {"sha256": {name: sha(f"eval/test/assets/{name}") for name in test_assets}}, indent=2) + "\n")
train_assets = ["data/source/source.pt", "data/source/svd_llm_cr10.pt", "data/source/svd_llm_cr20.pt",
                "data/downloads/wikitext-2/valid.txt"]
Path("eval/train/frozen_assets.json").write_text(json.dumps(
    {"sha256": {name: sha(name) for name in train_assets}}, indent=2) + "\n")
print(open("eval/test/assets/MANIFEST.json").read())
print(open("eval/train/frozen_assets.json").read())
PY
