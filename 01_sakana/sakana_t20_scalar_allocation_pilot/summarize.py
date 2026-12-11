from pathlib import Path
from statistics import mean
import json,sys,random
runs=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]
assert len(runs)==(3 if runs[0]['pilot'] else 6)
t=[r['trace'] for r in runs]; rr=sum(t,[]); modes=list(rr[0]['arms'])
def acc(r,a,k=0):return r['audit'][0][k] if a=='stock' else r['oracle'] if a=='oracle' else r['arms'][a]['acc'][k]
def rate(rows,a,k=0):return 100*mean(acc(r,a,k) for r in rows)
ms=['stock',*modes,'oracle']
out={n:{a:[mean(rate(r[s],a,k) for r in t) for k in range(1 if a=='oracle' else 2)] for a in ms} for n,s in [('all',slice(None)),('early',slice(16)),('late',slice(-16,None))]}
out['headroom']=out['all']['oracle'][0]-max(out['all'][k][0] for k in ('frozen','concentrate','split','spread'))
out['by_damage']={i:{a:rate([r for r in rr if len(r['damaged'])==i],a) for a in ms} for i in (1,2,3)}
if not runs[0]['pilot']:
 def boot(x):
    rd=random.Random(1403);b=sorted(mean(rd.choices(x,k=6)) for j in range(10000));return [mean(x),b[250],b[9749],x]
 out['paired']={}
 for a,b in [('carry','wipe'),('carry','frozen'),('split','concentrate'),('spread','concentrate')]:
    z=[rate(r[-16:],a)-rate(r[-16:],b) for r in t]; y=[rate(r[:16],a)-rate(r[:16],b) for r in t]
    out['paired'][a+'-'+b]={'late':boot(z),'growth':boot([i-j for i,j in zip(z,y)]),'wins':sum(i>0 for i in z)}
 out['joint_wins']=sum(all(rate(r[-16:],'carry')>rate(r[-16:],b) for b in ('wipe','frozen')) for r in t)
 out['official']=[100*mean(r['ref'][i] for r in rr) for i in range(4)]
out['ledger']={a:{**{k:sum(r['arms'][a][k] for r in rr) for k in ('values','candidates','diagnostic_rows')},'nonpositive':sum(r['arms'][a]['reward']<=0 for r in rr),'actions':[sum(r['arms'][a]['action']==j for r in rr) for j in range(3)]} for a in modes}
print(json.dumps(out,indent=2))
