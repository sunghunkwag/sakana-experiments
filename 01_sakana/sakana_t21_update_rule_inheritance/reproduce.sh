#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${UPSTREAM:?Set UPSTREAM to the directory holding pinned cmm/ and plastic/ repos (see UPSTREAM.json)}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
dir="${1:-reproduced}"
mkdir -p "$dir"
seq 901 906 | xargs -P 3 -I@ python3 t21.py @ "$UPSTREAM" "$dir/@.json"
