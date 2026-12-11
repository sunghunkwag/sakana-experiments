#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
cache="${HYBRID_CACHE:-$(mktemp -d)}"
mkdir -p "$cache"
cache="$(realpath "$cache")"
clone() {
 if [[ ! -d "$cache/$1/.git" ]]; then git clone --no-checkout "$2" "$cache/$1"; fi
 git -C "$cache/$1" checkout --detach "$3"
}
clone jepa https://github.com/facebookresearch/vjepa2.git 204698b45b3712590f06245fbfba32d3be539812
clone liquid https://github.com/mlech26l/ncps.git 695ec22d7d1831f2ced67346ef7d2f08c525bd47
clone theta https://github.com/weightspacelabs/theta.git 7953fb4206bb00522661e397c56a4da22c9bd74d
pin=1ca50ef01360affdefa2f704371f9d51ba7291d8
for f in model/config.json model/model.safetensors preprocessing/lape_config.json preprocessing/lape_index.json preprocessing/lape.safetensors; do
 mkdir -p "$cache/checkpoint/$(dirname "$f")"
 if [[ ! -f "$cache/checkpoint/$f" ]]; then
  curl --fail --location --retry 2 "https://huggingface.co/weightspacelabs/theta-200M/resolve/$pin/$f" -o "$cache/checkpoint/$f.part"
  mv "$cache/checkpoint/$f.part" "$cache/checkpoint/$f"
 fi
done
(cd "$cache/checkpoint"; sha256sum -c "$root/CHECKPOINT.sha256")
sha256sum -c FROZEN.sha256
export PYTHONPATH="$cache/jepa:$cache/liquid:$cache/theta/src${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python pilot.py --checkpoint "$cache/checkpoint" "$@"
