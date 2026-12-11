#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HYBRID_CACHE="${HYBRID_CACHE:-$(mktemp -d)}"
mkdir -p "$HYBRID_CACHE"
export HYBRID_CACHE="$(realpath "$HYBRID_CACHE")"
# The prior script installs the exact source/checkpoints. It also runs the
# baseline; preserve the shipped fixed decoder delta for this audit.
delta="$PWD/result/theta_decoder_delta.pt"
sha256sum -c NONLINEAR_FROZEN.sha256
if [[ ! -f "$HYBRID_CACHE/checkpoint/model/model.safetensors" ]]; then
  snapshot="$(mktemp -d)"
  for f in reproduce_standalone.sh pilot.py reproduce.sh FROZEN.sha256 PROTOCOL.md UPSTREAM.txt CHECKPOINT.sha256; do cp "$f" "$snapshot/"; done
  bash "$snapshot/reproduce_standalone.sh" --smoke
fi
(cd "$HYBRID_CACHE/checkpoint"; sha256sum -c "$OLDPWD/CHECKPOINT.sha256")
export PYTHONPATH="$HYBRID_CACHE/jepa:$HYBRID_CACHE/liquid:$HYBRID_CACHE/theta/src${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python nonlinear.py --checkpoint "$HYBRID_CACHE/checkpoint" --delta "$delta" "$@"
