#!/usr/bin/env bash
set -euo pipefail
UP="$(realpath "${1:?Usage: bash reproduce.sh PINNED_UPSTREAM_ROOT}")"
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
python3 t32.py "$UP" "$T" {1011..1016}
for s in {1011..1016}; do cmp "$T/$s.json" raw/$s.json; done
python3 summarize.py
