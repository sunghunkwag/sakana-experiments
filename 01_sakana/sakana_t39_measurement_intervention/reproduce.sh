#!/usr/bin/env bash
set -euo pipefail
U="$(realpath "${1:?Supply parent of pinned official checkouts}")"
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=$(mktemp -d);trap 'rm -rf "$T"' EXIT
python3 t39.py "$U" "$T" {1081..1086}
for s in {1081..1086}; do cmp "$T/$s.json" "raw/$s.json";done
python3 summary.py
