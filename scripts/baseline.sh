#!/bin/bash
# The SVD-LLM baseline is produced with scripts/method.sh so it shares the same
# trained source model and calibration batches as A3.
set -euo pipefail

"$(cd "$(dirname "$0")" && pwd)/method.sh"
