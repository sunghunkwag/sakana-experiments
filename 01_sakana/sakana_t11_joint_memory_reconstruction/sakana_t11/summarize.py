import json,random,sys
from pathlib import Path
from statistics import mean
path=Path(sys.argv[1]); data=[json.loads((path/f'{i}.json').read_text()) for i in range(801,807)]
assert all(r['audit']==data[0]['audit'] for r in data)
def score(d,p):
    all_= []; h=[]; old=[]; new=[]
    assert len(p)==len(d['gold'])==384
    for g,seq,u in zip(d['gold'],p,d['updated']):
        all_.append(g==seq)
        for a,b,c in zip(g,seq,u):
            h.append(a==b);(new if c else old).append(a==b)
    return dict(all=mean(all_),acc=mean(h),updated=mean(new),untouched=mean(old))
s=[{key:{mode:score(d,p) for mode,p in d['pred'].items()} for key,d in r['raw'].items()} for r in data]
avg={k:{b:{m:mean(v[k][b][m] for v in s) for m in z} for b,z in q.items()} for k,q in s[0].items()}
def macro(v,arm,metric,low=1,rails=('global','delta')):
    return mean(v[f'{r}/{k}/{low}'][arm][metric] for r in rails for k in (4,5))
def cmp(a,b,metric,low=1,rails=('global','delta')):
    d=[macro(v,a,metric,low,rails)-macro(v,b,metric,low,rails) for v in s]
    rng=random.Random(24227);rr=sorted(mean(rng.choices(d,k=6)) for i in range(10000))
    return dict(mean=mean(d),win=sum(x>0 for x in d),ci95=[rr[250],rr[9749]])
macroavg={str(low):{a:{m:mean(macro(v,a,m,low) for v in s) for m in ('all','acc','updated','untouched')} for a in s[0]['global/4/0']} for low in (0,1)}
vs={b:{m:cmp('joint',b,m) for m in ('all','acc','updated','untouched')} for b in ('ridge','dot','sham','neural')}
rails={r:cmp('joint','ridge','acc',1,(r,)) for r in ('global','delta')}
gate=vs['ridge']['all']['mean']>=.05 and vs['ridge']['all']['win']>=5 and all(x['mean']>=0 for x in rails.values())
print(json.dumps(dict(avg=avg,macro=macroavg,comparisons=vs,rails=rails,promotion=gate,audit=data[0]['audit'],scores=s,budget={k:data[0][k] for k in ('params','steps','torch')}),indent=2))
