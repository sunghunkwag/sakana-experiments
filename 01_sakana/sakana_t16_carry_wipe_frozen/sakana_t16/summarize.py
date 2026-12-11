import json,random,sys
from pathlib import Path
from collections import Counter
from statistics import mean
runs=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(851,857)]
assert all(len(r['trace'])==36 and len(r['tables'][0])==18 for r in runs)
arms=('stock','carry','wipe','frozen')
for r in runs:
 for t in r['trace']:
  for x in arms[1:]:
   pair=t['actions'][x]['pair']
   assert len(pair)==len(set(pair))==2
   assert len(t['actions'][x]['feedback'])==2
def metric(r,mode,j=0,s=slice(None)):return mean(t[mode][j] for t in r['trace'][s])
def ci(v):
    rng=random.Random(812);a=sorted(mean(rng.choices(v,k=6)) for _ in range(10000))
    return dict(delta=mean(v),wins=sum(x>0 for x in v),ci95=[a[250],a[9749]])
windows={'early':slice(0,12),'middle':slice(12,24),'late':slice(24,36),'all':slice(None)}
avg={k:{a:[mean(metric(r,a,j,s) for r in runs) for j in (0,1)] for a in arms} for k,s in windows.items()}
cmp={}
for a in ('wipe','frozen'):
    v=[metric(r,'carry',0,windows['late'])-metric(r,a,0,windows['late']) for r in runs]
    cmp[a]=ci(v)
joint=sum(metric(r,'carry',0,windows['late'])>max(metric(r,a,0,windows['late']) for a in ('wipe','frozen')) for r in runs)
growth=ci([(metric(r,'carry',0,windows['late'])-metric(r,'wipe',0,windows['late']))-(metric(r,'carry',0,windows['early'])-metric(r,'wipe',0,windows['early'])) for r in runs])
expenditure={a:dict(trials=2*36*6,failed=sum(t['actions'][a]['failed'] for r in runs for t in r['trace']),candidate_scores=sum(t['actions'][a]['candidate_scores'] for r in runs for t in r['trace']),pair_histogram=dict(Counter('-'.join(map(str,t['actions'][a]['pair'])) for r in runs for t in r['trace']))) for a in arms[1:]}
print(json.dumps(dict(avg=avg,comp=cmp,joint=joint,passed=joint>=5 and min(c['delta'] for c in cmp.values())>=.02,growth=growth,growing=growth['delta']>=.02 and growth['wins']>=5,expenditure=expenditure,oracle_menu=mean(max(p[0] for p in t['test']) for r in runs for t in r['tables'][1]),frozen=[r['frozen'] for r in runs],operators=runs[0]['operators'],params=runs[0]['models'][0]),indent=2))
