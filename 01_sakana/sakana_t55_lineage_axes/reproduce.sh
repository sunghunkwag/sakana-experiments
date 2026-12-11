#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c FROZEN.sha256
mkdir -p raw replay
python t55.py refs
for arm in ga rs qd_pca qd_ll; do
  for s in 5501 5502 5503 5504 5505 5506 5507 5508 5509 5510; do
    echo "$arm $s"
  done
done | xargs -P 2 -n 2 python t55.py run
python t55.py summary
python t55.py run qd_ll 5501 replay
cmp raw/run_qd_ll_5501.json replay/run_qd_ll_5501.json
