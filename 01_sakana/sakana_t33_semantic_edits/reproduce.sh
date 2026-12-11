#!/usr/bin/env bash
set -euo pipefail
UP="$(realpath "${1:?Usage: bash reproduce.sh PINNED_UPSTREAM_ROOT}")"
cd "$(dirname "$0")"
sha256sum -c FROZEN.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir "$T/pilot" "$T/audit"
python3 t33.py "$UP" pilot "$T/pilot" {1017..1019}
for s in {1017..1019}; do cmp "$T/pilot/$s.json" "pilot/$s.json"; done
if [ -f summary.json ]; then
  python3 t33.py "$UP" audit "$T/audit" {1021..1026}
  for s in {1021..1026}; do cmp "$T/audit/$s.json" raw/$s.json; done
fi
