#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
out="$(mktemp -d)"
OPENBLAS_NUM_THREADS=1 python test.py "$out"
cmp raw/raw.json "$out/raw.json"
cmp raw/summary.json "$out/summary.json"
