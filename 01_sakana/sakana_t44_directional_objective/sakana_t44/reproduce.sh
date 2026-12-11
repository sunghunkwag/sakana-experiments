#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t44.py dev
python t44.py audit
python t44.py replay --dir replay
cmp raw/1131.json replay/1131.json
