from pathlib import Path
from statistics import mean
import json,random
runs=[json.loads(x.read_text()) for x in sorted(Path('raw').glob('*.json'))]
assert len(runs)==6
def boot(x):
 r=random.Random(318);z=sorted(mean(r.choices(x,k=6)) for i in range(10000))
 return [mean(x),z[250],z[9749],x]
m=list(runs[0]['final'])
out={'final':{k:mean(r['final'][k] for r in runs) for k in m},'efficacy':{},'probe':{},'ledger':{}}
for k in m[1:]:
 p=[100*(r['final'][k]-r['final']['carry'])/r['final'][k] for r in runs]
 out['efficacy'][k]=[boot(p),sum(x>0 for x in p)]
for k in ['frozen','wipe']:
 hi=[r['probe']['11']['carry']['gain']-r['probe']['11'][k]['gain'] for r in runs]
 lo=[r['probe']['0']['carry']['gain']-r['probe']['0'][k]['gain'] for r in runs]
 out['probe'][k]=dict(late=boot(hi),growth=boot([x-y for x,y in zip(hi,lo)]))
out['probe_gain']={e:{k:mean(r['probe'][e][k]['gain'] for r in runs) for k in ('carry','frozen','wipe')} for e in ('0','11')}
out['joint_efficacy']=sum(all(r['final']['carry']<r['final'][k] for k in ('frozen','wipe')) for r in runs)
out['joint_improver']=sum(all(r['probe']['11']['carry']['gain']>r['probe']['11'][k]['gain'] for k in ('frozen','wipe')) for r in runs)
for k in m:
 v=[z[k] for r in runs for z in r['trace']]
 out['ledger'][k]={**{j:sum(x[j] for x in v) for j in ('fits','rejected','duplicate')},'accepted':sum(x['selected']!=0 for x in v)}
out['last_rules']={k:[r['trace'][-1][k]['rule'] for r in runs] for k in m}
print(json.dumps(out,indent=2))
