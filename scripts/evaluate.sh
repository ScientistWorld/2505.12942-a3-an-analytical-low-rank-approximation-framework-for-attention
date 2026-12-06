#!/bin/bash
# Canonical reproduction scores (same evaluator as the hidden test) -> scoring/scores.json.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m eval.test.evaluate --checkpoint-root checkpoints --out scoring/scores.json
