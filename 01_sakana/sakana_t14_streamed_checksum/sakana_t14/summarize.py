import json,random,sys
from pathlib import Path
from statistics import mean
runs=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(831,837)]
assert all(r['audit']==runs[0]['audit'] for r in runs)
def score(r):
    s={}
    for tag,d in r['raw'].items():
        s[tag]={}
        assert len(d['gold'])==384
        for mode,p in d['pred'].items():
            assert len(p)==384
            alls=[]; hits=[]; new=[]; old=[]
            for a,b,u in zip(d['gold'],p,d['updated']):
                alls.append(a==b)
                for i,j,k in zip(a,b,u):hits.append(i==j);(new if k else old).append(i==j)
            s[tag][mode]=dict(all=mean(alls),key=mean(hits),updated=mean(new),untouched=mean(old))
        assert all(not w or (v and m) for w,v,m in zip(d['diag']['covered_match'],d['diag']['covered'],d['diag']['match']))
        s[tag]['diag']={k:mean(v) for k,v in d['diag'].items()}
    return s
s=list(map(score,runs))
def macro(r,a,v,g):return mean(x[a][v] for k,x in r.items() if k.endswith('/'+g))
avg={g:{a:{v:mean(macro(r,a,v,g) for r in s) for v in d} for a,d in next(iter(s[0].values())).items()} for g in ('0.25','0.5')}
def delta(a,g):
    z=[macro(r,'checksum','all',g)-macro(r,a,'all',g) for r in s]
    rand=random.Random(56726);b=sorted(mean(rand.choices(z,k=6)) for _ in range(10000))
    return z,dict(delta=mean(z),wins=sum(i>0 for i in z),ci95=[b[250],b[9749]])
comp={a:delta(a,'0.5')[1] for a in ('base','refine','wrong')}
joint=sum(min(a,b)>0 for a,b in zip(delta('base','0.5')[0],delta('refine','0.5')[0]))
ok=comp['base']['delta']>=.03 and comp['refine']['delta']>=.02 and joint>=5 and all(delta(a,'0.25')[1]['delta']>=0 for a in ('base','refine'))
print(json.dumps(dict(avg=avg,comp=comp,joint=joint,passed=ok,audit=runs[0]['audit'],params=runs[0]['params'],scores=s),indent=2))
