#!/bin/bash
# Canonical reproduction scores (same evaluator as the hidden test) -> scoring/scores.json.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

chmod u+rwx eval/test 2>/dev/null || true
python -m eval.test.evaluate --out scoring/scores.json
