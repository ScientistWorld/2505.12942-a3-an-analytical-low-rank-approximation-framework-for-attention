#!/bin/bash
# The structured SVD baseline is produced with scripts/method.sh so it shares
# the same trained source model and compression budget as A3.
set -euo pipefail

"$(cd "$(dirname "$0")" && pwd)/method.sh"
