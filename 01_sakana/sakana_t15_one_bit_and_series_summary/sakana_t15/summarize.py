import json,random,sys
from pathlib import Path
from statistics import mean
runs=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(841,847)]
def score(d):
    s={};g=d['gold'];covered=d['covered'];assert len(g)==320
    initial=[x==y for x,y in zip(g,d['pred']['none'])]
    for a,z in d['pred'].items():
        assert len(z)==320
        q=[x==y for x,y in zip(g,z)]
        changes=d['probe'].get(a,[])
        if changes:
            assert len(changes)==320
            assert all(i>=0 and i<(len(g[0])+2)*3 and k in (0,1) and j in (0,1) for i,k,j in changes)
        s[a]=dict(all=mean(q),key=mean(x==y for v,w in zip(g,z) for x,y in zip(v,w)),gain=mean(b and not a0 for a0,b in zip(initial,q)),harm=mean(a0 and not b for a0,b in zip(initial,q)),covered=mean(covered),given_covered=mean(v for v,c in zip(q,covered) if c),fallback=mean(not r[2] for r in changes) if changes else 0)
    draws=[s.pop(f'random{i}') for i in range(8)]
    s['random']={k:mean(v[k] for v in draws) for k in draws[0]}
    return s
scores=[{k:score(v) for k,v in x['raw'].items()} for x in runs]
def macro(r,a,m,g):return mean(v[a][m] for k,v in r.items() if k.endswith('/'+g))
avg={g:{a:{m:mean(macro(r,a,m,g) for r in scores) for m in d} for a,d in next(iter(scores[0].values())).items()} for g in ('0.25','0.5')}
def dif(a,g):
    z=[macro(r,'utility','all',g)-macro(r,a,'all',g) for r in scores]
    rng=random.Random(12587);rr=sorted(mean(rng.choices(z,k=6)) for _ in range(10000))
    return z,dict(delta=mean(z),wins=sum(v>0 for v in z),ci95=[rr[250],rr[9749]])
ctrl=('random','latest','entropy')
comp={a:dif(a,'0.5')[1] for a in ctrl}
joint=sum(min(v)>0 for v in zip(*(dif(a,'0.5')[0] for a in ctrl)))
ok=all(x['delta']>=.02 for x in comp.values()) and joint>=5 and dif('none','0.25')[1]['delta']>=0
print(json.dumps(dict(avg=avg,comp=comp,joint=joint,passed=ok,params=runs[0]['params'],scores=scores),indent=2))
