from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]; assert len(R)==(3 if R[0]['pilot'] else 6)
T=[x['trace'] for x in R]; rows=sum(T,[]); M=list(rows[0]['arms'])
def rate(rs,m):return 100*mean(x['oracle'] if m=='oracle' else x['arms'][m]['gain'] for x in rs)
d={n:{m:mean(rate(r[s],m) for r in T) for m in [*M,'oracle']} for n,s in [('all',slice(None)),('early',slice(12)),('late',slice(-12,None))]}
d['headroom']=d['all']['oracle']-d['all']['context_frozen']
d['by_parent']={j:{m:rate([r for r in rows if r['ctx']==j],m) for m in [*M,'oracle']} for j in range(3)}
if not R[0]['pilot']:
 def boot(x):
    a=random.Random(371);z=sorted(mean(a.choices(x,k=6)) for i in range(10000));return [mean(x),z[250],z[9749],x]
 d['paired']={}
 for m in M[1:]:
    hi=[rate(r[-12:],M[0])-rate(r[-12:],m) for r in T];lo=[rate(r[:12],M[0])-rate(r[:12],m) for r in T]
    d['paired'][m]={'last':boot(hi),'growth':boot([x-y for x,y in zip(hi,lo)]),'wins':sum(x>0 for x in hi)}
 d['joint']=sum(all(rate(r[-12:],M[0])>rate(r[-12:],m) for m in M[1:]) for r in T)
d['ledger']={m:{k:sum(x['arms'][m][k] for x in rows) for k in ('fit','failed')} for m in M}
d['noops_syntactic']=sum(5-len(set(tuple(x) for x in [r['p'],*r['edit']])) for r in rows)
d['actual_fits_per_phase']=len(rows)*5
print(json.dumps(d,indent=2))
