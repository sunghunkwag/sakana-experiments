#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t43.py dev
python t43.py audit
python t43.py replay --dir replay
cmp raw/1121.json replay/1121.json
