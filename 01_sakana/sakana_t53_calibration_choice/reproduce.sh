#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t53.py dev
python t53.py audit
python t53.py replay replay
cmp raw/1221.json replay/1221.json
