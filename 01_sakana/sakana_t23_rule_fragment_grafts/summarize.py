from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]
assert len(R)==(3 if R[0]['pilot'] else 6)
T=[x['trace'] for x in R]; rows=sum(T,[]); M=list(rows[0]['arms'])
def rate(rs,m):return 100*mean(x['oracle'] if m=='oracle' else x['arms'][m]['gain'] for x in rs)
d={n:{m:mean(rate(r[s],m) for r in T) for m in [*M,'oracle']} for n,s in [('all',slice(None)),('early',slice(16)),('late',slice(-16,None))]}
d['headroom']=d['all']['oracle']-max(d['all'][m] for m in ('frozen','random','wipe'))
if not R[0]['pilot']:
 def boot(x):
    a=random.Random(223);z=sorted(mean(a.choices(x,k=6)) for i in range(10000));return [mean(x),z[250],z[9749],x]
 d['paired']={}
 for m in M[1:]:
    hi=[rate(r[-16:],M[0])-rate(r[-16:],m) for r in T];lo=[rate(r[:16],M[0])-rate(r[:16],m) for r in T]
    d['paired'][m]={'last':boot(hi),'growth':boot([x-y for x,y in zip(hi,lo)]),'wins':sum(x>0 for x in hi)}
 d['joint']=sum(all(rate(r[-16:],M[0])>rate(r[-16:],m) for m in M[1:]) for r in T)
d['ledger']={m:{k:sum(x['arms'][m][k] for x in rows) for k in ('fits','failed')} for m in M}
d['actual_fits_per_phase']=8*len(rows)
d['carry_wipe_different_choices']=sum(x['arms']['carry']['choice']!=x['arms']['wipe']['choice'] for x in rows)
d['high_context_episodes']=sum(x['context'] for x in rows)
print(json.dumps(d,indent=2))
