#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${UPSTREAM:?Path containing CMM and Plastic pinned checkouts named cmm and plastic}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
out="${1:-reproduced}"
mkdir -p "$out"
seq 937 939 | xargs -P "${JOBS:-3}" -I@ python3 t25.py @ "$UPSTREAM" "$out/@.json" --pilot
python3 summarize.py "$out" > "$out/summary.json"
