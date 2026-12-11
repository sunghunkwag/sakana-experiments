import json,random,sys
from statistics import mean
from pathlib import Path
data=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(811,817)]
def lane(x,arr):
    f=x['fast'];b=x['benefit']; n=len(f)
    assert len(arr)==n//5 and len(set(arr))==len(arr)
    assert all(sum(j//40==i for j in arr)==8 for i in range(n//40))
    rescue=sum(b[j]==1 for j in arr)/n;harm=sum(b[j]==-1 for j in arr)/n
    return dict(acc=mean(f)+rescue-harm,rescue=rescue,harm=harm,budget=len(arr)/n)
def ctrl(x):
    r={arm:lane(x,arr) for arm,arr in x['select'].items()}
    rng=[lane(x,arr) for arr in x['random']]
    r['random']={k:mean(d[k] for d in rng) for k in rng[0]}
    f=x['fast'];b=x['benefit']
    assert all(v-int(y)==z for v,y,z in zip(x['slow'],f,b))
    r['all_fast']=dict(acc=mean(f),rescue=0,harm=0,budget=0)
    r['all_slow']=dict(acc=mean(x['slow']),rescue=mean(z==1 for z in b),harm=mean(z==-1 for z in b),budget=1)
    return r
scores=[{k:ctrl(v) for k,v in d['raw'].items()} for d in data]
def aggregate(filter_):
    return [{a:{m:mean(v[a][m] for k,v in s.items() if filter_(k)) for m in ('acc','rescue','harm','budget')} for a in next(iter(s.values()))} for s in scores]
names=['macro','0.25','0.5','4','5']
splits=[aggregate(f) for f in (lambda k: True,lambda k:k.endswith('/0.25'),lambda k:k.endswith('/0.5'),lambda k:'/4/' in k,lambda k:'/5/' in k)]
avg={n:{a:{m:mean(s[a][m] for s in h) for m in h[0][a]} for a in h[0]} for n,h in zip(names,splits)}
comp={}
for ctl in ('random','margin','residual','cmm'):
    d=[s['learned']['acc']-s[ctl]['acc'] for s in splits[0]];rng=random.Random(32198)
    t=sorted(mean(rng.choices(d,k=6)) for _ in range(10000))
    comp[ctl]=dict(mean=mean(d),wins=sum(x>0 for x in d),ci95=[t[250],t[9749]])
controls=('random','margin','residual')
joint=sum(s['learned']['acc']>max(s[a]['acc'] for a in controls) for s in splits[0])
gate=joint>=5 and all(comp[a]['mean']>=.02 for a in controls) and avg['0.5']['learned']['acc']>=avg['0.5']['random']['acc']
print(json.dumps(dict(avg=avg,scores=scores,comparisons=comp,joint_wins=joint,pass_gate=gate,training={x:data[0][x] for x in ('steps','mlp_params','cmm_params')}),indent=2))
