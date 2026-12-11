from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))];assert len(R)==(3 if R[0]['pilot'] else 6)
out={}
for k in R[0]['trace']:
 T=[r['trace'][k] for r in R];rows=sum(T,[]);M=list(rows[0]['arms'])
 def rate(r,m):return mean(x['oracle'] if m=='oracle' else x['arms'][m]['gain'] for x in r)
 D={n:{m:mean(rate(r[s],m) for r in T) for m in [*M,'oracle']} for n,s in [('all',slice(None)),('early',slice(14)),('late',slice(-14,None))]}
 D['headroom']=D['all']['oracle']-D['all']['fixed']
 D['ledger']={m:{a:sum(r['arms'][m][a] for r in rows) for a in ('attempts','fits','outage','invalid','poor')} for m in M}
 D['forced']={m:rate([r for r in rows if r['forced']],m) for m in M}
 D['diff_all']=sum(r['arms']['split']['selected']!=r['arms']['all']['selected'] for r in rows)
 if not R[0]['pilot']:
    def boot(x):
        q=random.Random(761);v=sorted(mean(q.choices(x,k=6)) for i in range(10000));return [mean(x),v[250],v[9749],x]
    D['paired']={}
    for m in M[1:]:
        a=[rate(r[-14:],'split')-rate(r[-14:],m) for r in T];b=[rate(r[:14],'split')-rate(r[:14],m) for r in T]
        D['paired'][m]=dict(late=boot(a),growth=boot([x-y for x,y in zip(a,b)]),wins=sum(x>0 for x in a))
    D['joint']=sum(all(rate(r[-14:],'split')>rate(r[-14:],m) for m in M[1:]) for r in T)
 out[k]=D
out['simulated_audit_fits']=sum(1+sum(v['ok'] for v in row['candidates']) for r in R for row in r['audit'])
print(json.dumps(out,indent=2))
