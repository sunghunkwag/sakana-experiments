#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t40.py dev
python t40.py audit
python t40.py replay --dir replay
cmp raw/1091.json replay/1091.json
