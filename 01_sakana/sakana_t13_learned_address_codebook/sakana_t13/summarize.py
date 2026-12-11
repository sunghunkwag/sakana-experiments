import json,random,sys
from pathlib import Path
from statistics import mean
runs=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(821,827)]
def scores(r):
    s={}
    for k,row in r['raw'].items():
        s[k]={}
        for mode,p in row['pred'].items():
            assert len(p)==len(row['gold'])==512
            all_=[];key=[];updated=[];untouched=[];stale=[]
            for g,z,v,o in zip(row['gold'],p,row['updated'],row['old']):
                all_.append(g==z)
                for a,b,c,d in zip(g,z,v,o):
                    t=a==b;key.append(t)
                    (updated if c else untouched).append(t)
                    if c:stale.append(b==d)
            s[k][mode]={a:mean(v) for a,v in [('all',all_),('key',key),('updated',updated),('untouched',untouched),('stale',stale)]}
    return s
s=[scores(r) for r in runs]
arms=tuple(s[0]['global/4/0.5'])
def macro(d,arm,v,grid,rail=''):
    return mean(x[arm][v] for k,x in d.items() if k.endswith('/'+grid) and k.startswith(rail))
avg={str(g):{a:{v:mean(macro(d,a,v,g) for d in s) for v in ('all','key','updated','untouched','stale')} for a in arms} for g in ('0.25','0.5')}
def delta(a,g='0.5',v='all',rail=''):
    return [macro(x,'learned',v,g,rail)-macro(x,a,v,g,rail) for x in s]
def ci(d):
    rng=random.Random(53467);p=sorted(mean(rng.choices(d,k=6)) for _ in range(10000))
    return dict(delta=mean(d),wins=sum(x>0 for x in d),ci95=[p[250],p[9749]])
ctrl=('signed','orthogonal','geometry')
comp={a:ci(delta(a)) for a in ctrl}
joint=sum(min(z)>0 for z in zip(*(delta(a) for a in ctrl)))
rails={r:ci(delta('signed',v='key',rail=r)) for r in ('global','delta')}
mild={a:ci(delta(a,'0.25')) for a in ctrl}
gate=joint>=5 and all(c['delta']>=.03 for c in comp.values()) and min(c['delta'] for c in rails.values())>=0 and min(c['delta'] for c in mild.values())>=-.02
geo={a:{k:mean(r['frames'][a][k] for r in runs) for k in ('max_abs','mean_abs')} for a in ('signed','orthogonal','geometry','learned')}
print(json.dumps(dict(avg=avg,scores=s,comp=comp,rails=rails,mild=mild,joint=joint,pass_gate=gate,geometry=geo,neural_params=runs[0]['neural_params']),indent=2))
