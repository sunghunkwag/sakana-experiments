#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
d="$(mktemp -d)"
python t45.py dev --dir "$d"
for f in raw/*.json; do cmp "$f" "$d/${f##*/}"; done
python -c 'import json; assert not json.load(open("raw/dev.json"))["gate_open"]'
