#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-reproduced}"
sha256sum -c FROZEN.sha256
if [[ -z "${UPSTREAM:-}" ]]; then
  mkdir -p upstream
  [[ -d upstream/cmm/.git ]] || git clone https://github.com/SakanaAI/continuous-memory-machines.git upstream/cmm
  [[ -d upstream/plastic/.git ]] || git clone https://github.com/SakanaAI/plastic-rnns.git upstream/plastic
  git -C upstream/cmm checkout --detach 2bdb6a4d9720aa5014cdb13fc9edcea701952fc7
  git -C upstream/plastic checkout --detach bbd20a0cefab40398e27b8118ecd2ed92d5729c0
  UPSTREAM=upstream
fi
mkdir -p "$out/pilot" "$out/raw"
seq 887 889 | xargs -P "${JOBS:-3}" -I@ python3 t20.py --seed @ --pilot --upstream "$UPSTREAM" --out "$out/pilot/@.json"
python3 summarize.py "$out/pilot" > "$out/pilot_summary.json"
cmp pilot_summary.json "$out/pilot_summary.json"
if python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["headroom"]<2)' "$out/pilot_summary.json"; then
  seq 891 896 | xargs -P "${JOBS:-3}" -I@ python3 t20.py --seed @ --upstream "$UPSTREAM" --out "$out/raw/@.json"
  python3 summarize.py "$out/raw" > "$out/summary.json"
fi
