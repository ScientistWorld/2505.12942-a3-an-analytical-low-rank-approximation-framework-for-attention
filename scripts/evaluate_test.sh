#!/bin/bash
# Hidden test: runs every compressor scripts/compressors/<name>.sh on the hidden source
# models held in eval/test/assets/ and scores the outputs on the held-out text
# -> scoring/scores_test.json.  No arguments.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

chmod u+rwx eval/test 2>/dev/null || true  # eval/test is locked while compressors run; undo a killed run
rm -f scoring/scores_test.json
python -m eval.test.evaluate --out scoring/scores_test.json
