#!/bin/bash
# One-time gym construction (already done; every output is committed).  Each step is
# skipped when its output exists.
#   1. the frozen public source model                 -> data/source/source.pt (GPU, ~15 min)
#   2. the public calibration windows (128 x 129)     -> data/source/calibration.pt
#   3. the public same-budget SVD-LLM anchors         -> data/source/svd_llm_cr{10,20}.pt
#   4. eval/train/frozen_assets.json (sha256 of the public instance and the validation text)
#   5. the hidden-test instances, where eval/test/ is present (GPU, ~35 min):
#      python -m eval.test.build_assets  -> eval/test/assets/ + MANIFEST.json
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/source
if [ ! -f data/source/source.pt ]; then
  python -m data.build_source --data-dir data/downloads --out data/source/source.pt
fi
if [ ! -f data/source/calibration.pt ]; then
  python - <<'PY'
import torch
from data.task_io import make_calibration_windows
from data.wikitext_bytes import load_split
torch.save(make_calibration_windows(load_split("data/downloads", "train"), 128, 128, seed=0), "data/source/calibration.pt")
PY
fi
if [ ! -f data/source/svd_llm_cr10.pt ] || [ ! -f data/source/svd_llm_cr20.pt ]; then
  python -m baseline.svd_llm --source data/source/source.pt --calibration data/source/calibration.pt \
    --out-dir data/source --out-prefix svd_llm_ --budgets 10,20
fi
python - <<'PY'
import hashlib, json
from pathlib import Path
names = ["data/source/source.pt", "data/source/calibration.pt", "data/source/svd_llm_cr10.pt",
         "data/source/svd_llm_cr20.pt", "data/downloads/wikitext-2/valid.txt"]
manifest = {"sha256": {n: hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in names}}
Path("eval/train/frozen_assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY
if [ -f eval/test/build_assets.py ]; then
  chmod u+rwx eval/test 2>/dev/null || true
  python -m eval.test.build_assets --data-dir data/downloads
fi
