#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${UPSTREAM:?Point to the directory holding two pinned official checkouts}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
out="${1:-reproduced}"
mkdir -p "$out"
seq 957 959 | xargs -P "${JOBS:-3}" -I@ python3 t27.py @ "$UPSTREAM" "$out/@.json" --pilot
python3 summarize.py "$out" > "$out/summary.json"
