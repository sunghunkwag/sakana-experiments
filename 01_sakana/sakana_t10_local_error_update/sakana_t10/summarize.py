import json,sys,random
from pathlib import Path
from statistics import mean
d=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(791,797)]
arms=d[0]['raw']['3']['pred']; out={}
for a in arms:
    out[a]=[]
    for s in d:
        rec={}
        for k,x in s['raw'].items():
            p=x['pred'][a];y=x['gold']
            assert len(p)==len(y)==768
            hit=[]; success=[]; changed=[]; stable=[]; stale=[]; ages=[[] for _ in range(int(k))]; age_up=[[] for _ in ages];age_st=[[] for _ in ages]
            for pi,yi,oi,ui,gi in zip(p,y,x['old'],x['updated'],x['age']):
                hit.append(pi==yi)
                for j,t,o,u,g in zip(pi,yi,oi,ui,gi):
                    c=j==t;success.append(c);(changed if u else stable).append(c)
                    ages[g].append(c);(age_up if u else age_st)[g].append(c)
                    if u:stale.append(j==o)
            rec[k]={'acc':mean(success),'all':mean(hit),'updated':mean(changed),'unchanged':mean(stable),'stale':mean(stale)}
            for label,agg in [('age',ages),('updated_age',age_up),('stable_age',age_st)]:
                for i,st in enumerate(agg):
                    rec[k][f'{label}_{i}']=mean(st) if st else None
            if a in x['flip_counts']:
                n,f,c,r=x['flip_counts'][a]
                rec[k].update(collateral_per_op=f/n,collateral_given_correct=f/c,corrected_per_op=r/n)
        out[a].append(rec)
assert all(v['acc']==1 for s in out['oracle'] for v in s.values())
def macro(s,metric='acc'):return mean(s[k][metric] for k in ('4','5'))
def comp(a,b):
    z={}
    for key in ('acc','updated','unchanged','all'):
        delta=[macro(x,key)-macro(y,key) for x,y in zip(out[a],out[b])]
        rng=random.Random(41323);rs=sorted(mean(rng.choices(delta,k=6)) for _ in range(10000))
        z[key]=dict(delta=mean(delta),wins=sum(i>0 for i in delta),ci95=[rs[250],rs[9749]])
    return z
compares={b:comp('delta',b) for b in ('global','add','sham')}
c=compares['global']
pass_gate=c['acc']['delta']>=.03 and c['acc']['wins']>=5 and c['unchanged']['delta']>=.05 and c['updated']['delta']>=-.02 and compares['sham']['acc']['delta']>=.05
n=comp('delta_neural','delta')
avg={}
for a,v in out.items():
    avg[a]={}
    for k in v[0]:
        temp={}
        for j in v[0][k]:
            nums=[r[k][j] for r in v if r[k][j] is not None]
            temp[j]=mean(nums) if nums else None
        avg[a][k]=temp
print(json.dumps(dict(avg=avg,scores=out,compares=compares,delta_pass=pass_gate,neural_comp=n,neural_pass=n['acc']['delta']>=.05 and n['acc']['wins']>=5,budget={k:d[0][k] for k in ('params','tokens','updates','torch')}),indent=2))
