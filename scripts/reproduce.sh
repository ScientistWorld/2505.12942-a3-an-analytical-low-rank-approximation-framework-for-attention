#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

scripts/download.sh
scripts/method.sh
scripts/evaluate.sh checkpoints/a3_tiny
