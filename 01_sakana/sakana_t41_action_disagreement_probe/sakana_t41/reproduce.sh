#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t41.py dev
python t41.py audit
python t41.py replay --dir replay
cmp raw/1101.json replay/1101.json
