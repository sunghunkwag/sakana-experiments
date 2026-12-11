from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))];assert len(R)==(3 if R[0]['pilot'] else 6)
T=[r['trace'] for r in R];rows=sum(T,[]);M=list(rows[0]['arms'])
def rate(r,m):return mean(x['oracle'] if m=='oracle' else x['arms'][m]['gain'] for x in r)
D={n:{m:mean(rate(r[s],m) for r in T) for m in [*M,'oracle']} for n,s in [('all',slice(None)),('early',slice(16)),('late',slice(-16,None))]}
D['headroom']=D['all']['oracle']-max(D['all'][k] for k in ('fixed','diverse','sham','none'))
D['ledger']={m:{k:sum(x['arms'][m][k] for x in rows) for k in ('false_excluded','useful','fits','micro','failed')} for m in M}
D['simulator_fits']=len(rows)*9
D['different_selected']=sum(r['arms']['carry']['selected']!=r['arms']['wipe']['selected'] for r in rows)
if not R[0]['pilot']:
 def boot(x):
    q=random.Random(355);v=sorted(mean(q.choices(x,k=6)) for i in range(10000));return [mean(x),v[250],v[9749],x]
 D['paired']={}
 for a,b in [('carry',m) for m in M[1:]]+[('fixed','none')]:
    hi=[rate(r[-16:],a)-rate(r[-16:],b) for r in T];lo=[rate(r[:16],a)-rate(r[:16],b) for r in T]
    D['paired'][a+'-'+b]=dict(late=boot(hi),growth=boot([x-y for x,y in zip(hi,lo)]),wins=sum(x>0 for x in hi))
 D['joint']=sum(all(rate(r[-16:],'carry')>rate(r[-16:],b) for b in M[1:]) for r in T)
print(json.dumps(D,indent=2))
