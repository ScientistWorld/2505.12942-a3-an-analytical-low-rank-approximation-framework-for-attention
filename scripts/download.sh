#!/bin/bash
# Downloads: WikiText-2 raw train + valid text (about 12 MB on disk) into data/downloads/.
# The WikiText-2 *test* split is not downloaded here: the held-out test text is
# shipped only inside eval/test/assets/ (hash-checked by the hidden test).
# The frozen public source, its calibration windows and SVD-LLM anchors are committed in data/source/
# (rebuild them with scripts/build_frozen_assets.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/downloads/wikitext-2"
mkdir -p "$OUT"

BASE="https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2"
for split in train valid; do
  if [ ! -e "$OUT/${split}.txt" ]; then
    curl -L --fail -o "$OUT/${split}.txt" "$BASE/${split}.txt"
  fi
done
