from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]; assert len(R)==(3 if R[0]['pilot'] else 6)
T=[r['trace'] for r in R]; z=sum(T,[]); M=list(z[0]['arms'])
def rate(r,m,k=0):
 return 100*mean(x['oracle'] if m=='oracle' else x['arms'][m]['metrics'][k] for x in r)
D={n:{m:[mean(rate(r[s],m,k) for r in T) for k in range(1 if m=='oracle' else 3)] for m in [*M,'oracle']} for n,s in [('all',slice(None)),('early',slice(16)),('late',slice(-16,None))]}
D['headroom']=min(D['all'][k][0] for k in ('none','quadratic','fixed'))-D['all']['oracle'][0]
D['by_kind']={n:{m:rate([r for r in z if r['kind']==n],m) for m in M} for n in range(3)}
D['ledger']={m:{k:sum(r['arms'][m][k] for r in z) for k in ('fits','failed')} for m in M}
D['simulated_audit_fits']=len(z)*len(R[0]['names'])
D['different_selected_carry_wipe']=sum(r['arms']['carry']['choice']!=r['arms']['wipe']['choice'] for r in z)
if not R[0]['pilot']:
 def boot(x):
    q=random.Random(239);v=sorted(mean(q.choices(x,k=6)) for i in range(10000));return [mean(x),v[250],v[9749],x]
 D['paired']={}
 for m in ('wipe','random','fixed'):
    a=[rate(r[-16:],m)-rate(r[-16:],'carry') for r in T]; b=[rate(r[:16],m)-rate(r[:16],'carry') for r in T]
    D['paired'][m]=dict(late=boot(a),growth=boot([x-y for x,y in zip(a,b)]),wins=sum(x>0 for x in a))
 D['joint']=sum(all(rate(r[-16:],m)>rate(r[-16:],'carry') for m in ('wipe','random','fixed')) for r in T)
print(json.dumps(D,indent=2))
