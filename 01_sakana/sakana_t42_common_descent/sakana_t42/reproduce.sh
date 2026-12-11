#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t42.py dev
python t42.py audit
python t42.py replay --dir replay
cmp raw/1111.json replay/1111.json
