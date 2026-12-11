import sys, json, random, statistics
from pathlib import Path
avg=statistics.mean
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('t4')
rows=sorted([json.loads(p.read_text()) for p in src.glob('*.json')],key=lambda r:r['seed'])
assert [r['seed'] for r in rows]==list(range(731,737))
assert {(r['params'],r['updates']) for r in rows}=={(3561,240)}
modes=('full','freeze','sham')
scens=('clean','periodic','burst','overwrite')
delays=('32','48')
short=[avg(r['short'][d]['clean'] for d in ('4','8')) for r in rows]
as_array={m:{s:[avg(r['long'][d][m][s] for d in delays) for r in rows] for s in scens} for m in modes}
est={m:{s:avg(vals) for s,vals in vv.items()} for m,vv in as_array.items()}
n={m:[avg(v) for v in zip(as_array[m]['periodic'],as_array[m]['burst'])] for m in modes}
def effect(x,y):
    ds=[a-b for a,b in zip(x,y)];g=random.Random(733)
    q=sorted(avg(g.choices(ds,k=len(ds))) for _ in range(10000))
    return dict(delta=avg(ds),paired=ds,interval=[q[249],q[9749]])
deltas={m:effect(n['freeze'],n[m]) for m in ('full','sham')}
wins=sum(x>y and x>z for x,y,z in zip(n['freeze'],n['full'],n['sham']))
gate=all(x['delta']>=.05 for x in deltas.values()) and wins>=5 and est['freeze']['clean']-est['full']['clean']>=-.02
overwrite=est['freeze']['overwrite']>=.6 and est['freeze']['overwrite']-est['full']['overwrite']>=-.02
print(json.dumps(dict(seeds=[r['seed'] for r in rows],short_mean=avg(short),short_per_seed=short,short_gate=avg(short)>=.7 and sum(x>=.65 for x in short)>=5,
    long_mean=est,long_by_delay={d:{m:{s:avg(r['long'][d][m][s] for r in rows) for s in scens} for m in modes} for d in delays},
    noisy_mean={m:avg(v) for m,v in n.items()},noisy_deltas=deltas,joint_wins=wins,gate=gate,overwrite_guardrail=overwrite),indent=2))
