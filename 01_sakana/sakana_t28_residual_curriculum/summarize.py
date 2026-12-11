from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]; assert len(R)==(3 if R[0]['pilot'] else 6)
T=[r['trace'] for r in R];rows=sum(T,[]);M=list(rows[0]['arms'])
def rate(r,m):return mean(x['oracle'] if m=='oracle' else x['arms'][m]['gain'] for x in r)
D={n:{m:mean(rate(r[s],m) for r in T) for m in [*M,'oracle']} for n,s in [('all',slice(None)),('early',slice(14)),('late',slice(-14,None))]}
D['headroom']=D['all']['oracle']-max(D['all'][k] for k in ('fixed','uniform','random_cases','sham'))
D['ledger']={m:{k:sum(r['arms'][m][k] for r in rows) for k in ('fit','failed')} for m in M}
D['simulator_eval_fits']=len(rows)*7
D['diff_wipe']=sum(r['arms']['carry']['chosen']!=r['arms']['wipe']['chosen'] for r in rows)
if not R[0]['pilot']:
 def boot(x):
    q=random.Random(173);v=sorted(mean(q.choices(x,k=6)) for i in range(10000));return [mean(x),v[250],v[9749],x]
 D['paired']={}
 for a,b in [('carry',m) for m in ('wipe','fixed','random_editor')]+[('fixed','uniform'),('fixed','sham')]:
    hi=[rate(r[-14:],a)-rate(r[-14:],b) for r in T];lo=[rate(r[:14],a)-rate(r[:14],b) for r in T]
    D['paired'][a+'-'+b]={'last':boot(hi),'growth':boot([x-y for x,y in zip(hi,lo)]),'wins':sum(x>0 for x in hi)}
 D['joint']=sum(all(rate(r[-14:],'carry')>rate(r[-14:],b) for b in ('wipe','fixed','random_editor')) for r in T)
print(json.dumps(D,indent=2))
