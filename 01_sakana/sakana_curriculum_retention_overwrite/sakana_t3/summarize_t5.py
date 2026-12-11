import json,statistics,sys,random
from pathlib import Path
avg=statistics.mean
d=Path(sys.argv[1]) if len(sys.argv)>1 else Path('t5')
rows=[json.loads(s) for f in sorted(d.glob('*.jsonl')) for s in f.read_text().splitlines()]
seeds=list(range(741,747));policies=('full','reopen');delays=('32','48')
checks=('single_clean','single_noisy','double_clean','double_noisy')
key={(r['seed'],r['train']):r for r in rows}
assert len(rows)==len(key)==12 and set(key)=={(s,t) for s in seeds for t in policies}
assert {(r['params'],r['updates']) for r in rows}=={(3561,240)} and len({r['tokens'] for r in rows})==1
a={f'{t}/{ev}':{ch:[avg(key[s,t]['accuracy'][lag][ev][ch] for lag in delays) for s in seeds] for ch in checks} for t in policies for ev in policies}
means={m:{k:avg(v) for k,v in sc.items()} for m,sc in a.items()}
A='reopen/reopen'; B='full/full'
noisy=('single_noisy','double_noisy')
def diff(u,v):
    ds=[x-y for x,y in zip(u,v)]; g=random.Random(747)
    q=sorted(avg(g.choices(ds,k=6)) for _ in range(10000))
    return {'mean':avg(ds),'interval':[q[249],q[9749]],'per_seed':ds}
effects={k:diff(a[A][k],a[B][k]) for k in checks}
joint=sum(all(a[A][k][i]>=.65 for k in noisy) for i in range(6))
passed=all(means[A][k]>=.7 and effects[k]['mean']>=-.02 for k in noisy) and joint>=5 and any(effects[k]['mean']>=.05 for k in noisy)
print(json.dumps(dict(seeds=seeds,models=12,params=3561,tokens=rows[0]['tokens'],means=means,comparisons=effects,per_seed=a,joint=joint,gate=passed),indent=2))
