import itertools,json,statistics,sys
from pathlib import Path
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path('diagnostic_raw')
rows=[json.loads(v) for f in sorted(source.glob('*.jsonl')) for v in f.read_text().splitlines()]
by={(r['seed'],r['arm']):r['accuracy'] for r in rows}
arms=sorted({a for _,a in by})
assert len(rows)==len(by)==18 and len(arms)==6
assert set(by)==set(itertools.product((711,712,713),arms))
out={a:{d:{k:statistics.mean(by[s,a][d][k] for s in (711,712,713)) for k in ('random_cue','early_cue')} for d in ('4','12','16','32','48')} for a in arms}
assert all(r['params']==3433 and r['steps']==80 and all(a['n']==128 for a in r['accuracy'].values()) for r in rows)
print(json.dumps(out,indent=2))
