from pathlib import Path
from statistics import mean
from collections import Counter
import json,sys,random
runs=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]
assert len(runs)==6
T=[r['trace'] for r in runs]; allr=sum(T,[]); m=list(allr[0]['arms'])
def rate(rows,a,k=0):
 return 100*mean(r['stock'][k] if a=='stock' else r['oracle'] if a=='oracle' else r['arms'][a]['acc'][k] for r in rows)
def boot(x):
 rr=random.Random(251);b=sorted(mean(rr.choices(x,k=6)) for i in range(10000));return [mean(x),b[250],b[9749],x]
out={}
for w,s in [('all',slice(None)),('first16',slice(16)),('preshift',slice(24)),('postshift8',slice(24,32)),('last16',slice(-16,None))]:
 out[w]={a:[mean(rate(r[s],a,k) for r in T) for k in range(1 if a=='oracle' else 2)] for a in ['stock',*m,'oracle']}
out['paired']={}
for a,b in [('current','legacy_carry'),('current','legacy_wipe'),('hybrid_carry','current'),('hybrid_carry','hybrid_wipe')]:
 hi=[rate(r[-16:],a)-rate(r[-16:],b) for r in T];lo=[rate(r[:16],a)-rate(r[:16],b) for r in T]
 out['paired'][a+'-'+b]=dict(last=boot(hi),growth=boot([i-j for i,j in zip(hi,lo)]),wins=sum(i>0 for i in hi))
out['hybrid_joint_wins']=sum(all(rate(r[-16:],'hybrid_carry')>rate(r[-16:],b) for b in ['current','hybrid_wipe']) for r in T)
out['ledger']={a:{**{k:sum(r['arms'][a][k] for r in allr) for k in ['diag_rows','reads','candidate_scores']},'nonpositive':sum(r['arms'][a]['reward']<=0 for r in allr),'hit_pct':100*mean(r['arms'][a]['rail']==r['hidden'] for r in allr)} for a in m}
out['row_score_indices']=[r['method'] for r in runs]
out['neural_ref_pct']=[100*mean(r['official'][k] for r in allr) for k in (0,1)]
print(json.dumps(out,indent=2))
