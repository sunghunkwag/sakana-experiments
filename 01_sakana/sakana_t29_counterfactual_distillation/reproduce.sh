#!/usr/bin/env bash
set -euo pipefail
UP="$(realpath "${1:?Usage: bash reproduce.sh PINNED_UPSTREAM_ROOT}")"
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for seed in {981..986}; do
 python3 t29.py "$UP" "$seed" "$TMP/$seed.json"
 cmp "$TMP/$seed.json" "raw/$seed.json"
done
python3 summarize.py
