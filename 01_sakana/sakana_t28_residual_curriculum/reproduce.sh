#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${UPSTREAM:?Point at the directory holding both pinned checkouts}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
out="${1:-reproduced}"
mkdir -p "$out/pilot" "$out/raw"
seq 967 969 | xargs -P "${JOBS:-3}" -I@ python3 t28.py @ "$UPSTREAM" "$out/pilot/@.json" --pilot
python3 summarize.py "$out/pilot" > "$out/pilot_summary.json"
cmp pilot_summary.json "$out/pilot_summary.json"
seq 971 976 | xargs -P "${JOBS:-3}" -I@ python3 t28.py @ "$UPSTREAM" "$out/raw/@.json"
python3 summarize.py "$out/raw" > "$out/summary.json"
