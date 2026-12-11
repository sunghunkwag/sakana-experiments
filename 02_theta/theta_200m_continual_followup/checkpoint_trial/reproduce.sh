#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gitpin=7953fb4206bb00522661e397c56a4da22c9bd74d
modelpin=1ca50ef01360affdefa2f704371f9d51ba7291d8
root="${THETA_REPRO_DIR:-$(mktemp -d)}"
mkdir -p "$root"
root="$(realpath "$root")"
if [[ ! -d "$root/upstream/.git" ]]; then
  git clone --no-checkout https://github.com/weightspacelabs/theta.git "$root/upstream"
fi
git -C "$root/upstream" checkout --detach "$gitpin"
for f in model/config.json model/model.safetensors preprocessing/lape_config.json preprocessing/lape_index.json preprocessing/lape.safetensors; do
  mkdir -p "$root/checkpoint/$(dirname "$f")"
  if [[ ! -f "$root/checkpoint/$f" ]]; then
    curl --fail --location --retry 2 "https://huggingface.co/weightspacelabs/theta-200M/resolve/$modelpin/$f" -o "$root/checkpoint/$f.part"
    mv "$root/checkpoint/$f.part" "$root/checkpoint/$f"
  fi
done
(cd "$root/checkpoint"; sha256sum -c "$OLDPWD/CHECKPOINT.sha256")
sha256sum -c FROZEN.sha256
export PYTHONPATH="$root/upstream/src${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python trial.py "$root/checkpoint" --threads 3 --out "$root/results"
