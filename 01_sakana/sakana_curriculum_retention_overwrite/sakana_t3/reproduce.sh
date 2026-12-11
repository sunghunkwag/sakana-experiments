#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-replay}"
sha256sum -c FROZEN.sha256
if [[ -z "${UPSTREAM:-}" ]]; then
  mkdir -p upstream
  [[ -d upstream/cmm/.git ]] || git clone https://github.com/SakanaAI/continuous-memory-machines.git upstream/cmm
  [[ -d upstream/plastic/.git ]] || git clone https://github.com/SakanaAI/plastic-rnns.git upstream/plastic
  git -C upstream/cmm checkout --detach 2bdb6a4d9720aa5014cdb13fc9edcea701952fc7
  git -C upstream/plastic checkout --detach bbd20a0cefab40398e27b8118ecd2ed92d5729c0
  UPSTREAM=upstream
fi
mkdir "$out"
mkdir "$out/short" "$out/long" "$out/checkpoints"
seq 721 726 | xargs -P "${JOBS:-4}" -I@ python3 experiment.py --seed @ --upstream "$UPSTREAM" --out "$out/short/@.jsonl" --ckpt "$out/checkpoints"
arms=$(python3 summarize.py --short "$out/short" --arms)
if [[ -n "$arms" ]]; then
  seq 721 726 | xargs -P "${JOBS:-4}" -I@ python3 experiment.py --seed @ --upstream "$UPSTREAM" --out "$out/long/@.jsonl" --ckpt "$out/checkpoints" --long $arms
fi
python3 summarize.py --short "$out/short" --long "$out/long" > "$out/summary.json"
sha256sum -c FROZEN_T4.sha256
mkdir "$out/t4"
seq 731 736 | xargs -P "${JOBS:-4}" -I@ python3 freeze.py --seed @ --upstream "$UPSTREAM" --out "$out/t4/@.json"
python3 summarize_t4.py "$out/t4" > "$out/summary_t4.json"
sha256sum -c FROZEN_T5.sha256
mkdir "$out/t5"
seq 741 746 | xargs -P "${JOBS:-4}" -I@ python3 reopen.py --seed @ --upstream "$UPSTREAM" --out "$out/t5/@.jsonl"
python3 summarize_t5.py "$out/t5" > "$out/summary_t5.json"
