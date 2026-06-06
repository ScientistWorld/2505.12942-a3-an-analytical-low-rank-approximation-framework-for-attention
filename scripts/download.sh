#!/bin/bash
# Downloads: WikiText-2 raw text, about 13 MB on disk.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/downloads/wikitext-2"
mkdir -p "$OUT"

BASE="https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2"
for split in train valid test; do
  if [ ! -e "$OUT/${split}.txt" ]; then
    curl -L --fail -o "$OUT/${split}.txt" "$BASE/${split}.txt"
  fi
done
