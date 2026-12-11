#!/usr/bin/env bash
set -eu
U="$(realpath "${1:?Provide pinned upstream checkout parent}")"
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=$(mktemp -d);trap 'rm -rf "$T"' EXIT
python3 t37.py "$U" "$T" {1061..1066}
for s in {1061..1066};do cmp "$T/$s.json" "raw/$s.json";done
python3 summarize.py
