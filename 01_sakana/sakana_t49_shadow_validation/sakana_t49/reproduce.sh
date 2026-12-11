#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t49.py dev
python t49.py audit
python t49.py replay --dir replay
cmp raw/1181.json replay/1181.json
