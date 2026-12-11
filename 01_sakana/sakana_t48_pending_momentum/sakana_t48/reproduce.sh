#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t48.py dev
python t48.py audit
python t48.py replay --dir replay
cmp raw/1171.json replay/1171.json
