#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
sha256sum -c router/FROZEN.sha256
if [[ $# != 2 ]]; then
  echo "Usage: router/reproduce.sh /path/to/pinned/theta/source-checkout /path/to/pinned/checkpoint" >&2
  exit 2
fi
source_repo="$(realpath "$1")"
checkpoint="$(realpath "$2")"
[[ "$(git -C "$source_repo" rev-parse HEAD)" == 7953fb4206bb00522661e397c56a4da22c9bd74d ]]
(cd "$checkpoint"; sha256sum -c "$base/CHECKPOINT.sha256")
export PYTHONPATH="$source_repo/src${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python router.py "$checkpoint"
