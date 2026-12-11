#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t50.py dev
python t50.py audit
python t50.py replay --dir replay
cmp raw/1191.json replay/1191.json
