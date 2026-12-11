#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/jepa:$PWD/liquid:$PWD/../upstream/src:$PWD/../../sak_runtime/deps:$PWD/../deps200:$PWD/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python full_latent.py "$@"
