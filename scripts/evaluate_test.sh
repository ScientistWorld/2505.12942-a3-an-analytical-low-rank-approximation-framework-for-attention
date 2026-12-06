#!/bin/bash
# Hidden test: every checkpoints/cr10/*.pt and checkpoints/cr20/*.pt on the held-out
# WikiText-2 test text in eval/test/assets/ -> scoring/scores_test.json.  No arguments.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -f scoring/scores_test.json
python -m eval.test.evaluate --checkpoint-root checkpoints --out scoring/scores_test.json
