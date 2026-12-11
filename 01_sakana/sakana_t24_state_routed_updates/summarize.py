from pathlib import Path
from statistics import mean
import json,sys,random
R=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]
assert len(R)==(3 if R[0]['pilot'] else 6)
T=[r['trace'] for r in R]; rows=sum(T,[]);m=list(rows[0]['values'])
def rate(r,k):return mean(x['oracle'] if k=='oracle' else x['values'][k] for x in r)
o={n:{k:mean(rate(r[s],k) for r in T) for k in [*m,'oracle']} for n,s in [('all',slice(None)),('early',slice(16)),('late',slice(-16,None))]}
o['headroom']=o['all']['oracle']
o['counts']={k:{'charged_fits':len(rows)*(3 if k in ('carry','wipe','frozen') else 1),'failed':sum(r['fail'].get(k,0) for r in rows),'mean_a_selection':mean(r['scores'][r['ids'][k]][2] for r in rows)} for k in m}
o['simulator_fits']=16*len(rows)
if not R[0]['pilot']:
 def boot(x):
    rd=random.Random(19);z=sorted(mean(rd.choices(x,k=6)) for _ in range(10000));return [mean(x),z[250],z[9749],x]
 o['paired']={}
 for i,j in [('carry','wipe'),('carry','frozen'),('state','fixed'),('state','reverse'),('state','clock'),('state','random')]:
    a=[rate(r[-16:],i)-rate(r[-16:],j) for r in T];b=[rate(r[:16],i)-rate(r[:16],j) for r in T]
    o['paired'][i+'-'+j]={'last':boot(a),'growth':boot([x-y for x,y in zip(a,b)]),'wins':sum(x>0 for x in a)}
 o['meta_joint']=sum(all(rate(r[-16:],'carry')>rate(r[-16:],k) for k in ('wipe','frozen')) for r in T)
 o['state_joint']=sum(all(rate(r[-16:],'state')>rate(r[-16:],k) for k in ('fixed','reverse','clock','random')) for r in T)
print(json.dumps(o,indent=2))
