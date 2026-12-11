import json,random,sys
from pathlib import Path
from statistics import mean
runs=[json.loads(f.read_text()) for f in sorted(Path(sys.argv[1]).glob('[0-9]*.json'))]
assert runs
t=[r['trace'] for r in runs];allrows=sum(t,[])
modes=list(allrows[0]['arms'])
def rate(b,m,k=0):
    return 100*mean(z['stock'][k] if m=='stock' else z['oracle'] if m=='oracle' else z['arms'][m]['accuracy'][k] for z in b)
out={'seeds':[r['seed'] for r in runs]}
for n,k in [('all',slice(None)),('early',slice(0,16)),('late',slice(-16,None))]:
    out[n]={m:[mean(rate(r[k],m,j) for r in t) for j in range(1 if m=='oracle' else 2)] for m in ('stock',*modes,'oracle')}
out['headroom_pp']=out['all']['oracle'][0]-out['all']['frozen'][0]
if not runs[0]['pilot']:
    def boot(x):
        rr=random.Random(1047);z=sorted(mean(rr.choices(x,k=len(x))) for i in range(10000))
        return [mean(x),z[250],z[9749],x]
    out['paired']={}
    for m in modes[1:]:
        a=[rate(x[-16:],'carry')-rate(x[-16:],m) for x in t]
        b=[rate(x[:16],'carry')-rate(x[:16],m) for x in t]
        out['paired'][m]={'late':boot(a),'growth':boot([i-j for i,j in zip(a,b)])}
    out['joint_wins']=sum(all(rate(x[-16:],'carry')>rate(x[-16:],m) for m in ('wipe','frozen')) for x in t)
    out['official_reference_pp']=[100*mean(x['official_ref'][i][0] for x in allrows) for i in (0,1)]
out['ledger']={m:dict(reads=sum(r['arms'][m]['charged_reads'] for r in allrows),values=sum(r['arms'][m]['values'] for r in allrows),candidate_scores=sum(r['arms'][m]['candidate_scores'] for r in allrows),nonpositive=sum(r['arms'][m]['reward']<=0 for r in allrows),hit_rate=mean(r['arms'][m]['rail']==r['hidden_rail'] for r in allrows)) for m in modes}
print(json.dumps(out,indent=2))
