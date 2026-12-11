#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${UPSTREAM:?Point at the directory of the two pinned upstream clones}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
out="${1:-reproduced}"
mkdir -p "$out/pilot" "$out/raw"
seq 927 929 | xargs -P "${JOBS:-3}" -I@ python3 t24.py @ "$UPSTREAM" "$out/pilot/@.json" --pilot
python3 summarize.py "$out/pilot" > "$out/pilot_summary.json"
cmp pilot_summary.json "$out/pilot_summary.json"
seq 931 936 | xargs -P "${JOBS:-3}" -I@ python3 t24.py @ "$UPSTREAM" "$out/raw/@.json"
python3 summarize.py "$out/raw" > "$out/summary.json"
