#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t51.py dev
python t51.py audit
python t51.py replay replay
cmp raw/1201.json replay/1201.json
