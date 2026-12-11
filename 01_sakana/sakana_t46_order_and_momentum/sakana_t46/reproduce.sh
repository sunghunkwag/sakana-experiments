#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t46.py dev
python t46.py audit
python t46.py replay --dir replay
cmp raw/1151.json replay/1151.json
