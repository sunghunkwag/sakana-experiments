#!/usr/bin/env bash
set -euo pipefail
U="$(realpath "${1:?Provide pinned upstream checkout parent}")"
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
python3 t38.py "$U" "$T" {1071..1076}
for s in {1071..1076}; do cmp "$T/$s.json" raw/$s.json; done
python3 summary.py
