#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
python t54.py oracle
python t54.py dev
python t54.py audit
python t54.py replay replay
cmp raw/1231.json replay/1231.json
python t54.py bridge bridge
for s in 1221 1222 1223 1224 1225 1226; do
  cmp ../sakana_t53_calibration_choice/raw/$s.json bridge/$s.json
done
