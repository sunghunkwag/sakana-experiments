#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256
out="${1:-replay}"
mkdir -p upstream
if [[ ! -d upstream/cmm/.git ]]; then git clone https://github.com/SakanaAI/continuous-memory-machines.git upstream/cmm; fi
if [[ ! -d upstream/plastic/.git ]]; then git clone https://github.com/SakanaAI/plastic-rnns.git upstream/plastic; fi
git -C upstream/cmm checkout --detach 2bdb6a4d9720aa5014cdb13fc9edcea701952fc7
git -C upstream/plastic checkout --detach bbd20a0cefab40398e27b8118ecd2ed92d5729c0
mkdir "$out"
mkdir "$out/t1" "$out/t2"
seq 701 706 | xargs -P "${JOBS:-4}" -I@ python3 timescale.py --original . --seed @ --output "$out/t1/seed-@.jsonl"
sha256sum -c frozen_t2.sha256
seq 711 716 | xargs -P "${JOBS:-4}" -I@ python3 eventwrite.py --original . --seed @ --output "$out/t2/seed-@.jsonl"
sha256sum -c frozen_diagnostic.sha256
mkdir "$out/diagnostic"
seq 711 713 | xargs -P "${JOBS:-4}" -I@ python3 diagnostic.py --original . --seed @ --output "$out/diagnostic/seed-@.jsonl"
