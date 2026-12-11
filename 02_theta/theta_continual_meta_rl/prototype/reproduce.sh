#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c UPSTREAM.sha256
sha256sum -c FROZEN.sha256
python test_tokenizer.py
out="$(mktemp -d)"
python run.py dev --out "$out"
python run.py audit --out "$out"
for file in raw/*.json; do cmp "$file" "$out/${file##*/}"; done
printf 'Byte-identical paired output in %s\n' "$out"
