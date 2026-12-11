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
seq 811 816 | xargs -P "${JOBS:-4}" -I@ python3 t12.py --seed @ --upstream "$UPSTREAM" --out "$out/@.json" --timing "$out/@.timing.json"
python3 summarize.py "$out" > "$out/summary.json"
