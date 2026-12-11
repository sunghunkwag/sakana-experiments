import collections, json, random, statistics, sys
from pathlib import Path
T2="--t2" in sys.argv
if T2:
    from eventwrite import ARM
else:
    from timescale import ARM

ROOT=Path(__file__).resolve().parent
def summarize(rows):
    data={}
    for v in rows:
        key=(v['arm'],v['seed'])
        assert key not in data
        assert v['params']==3433 and v['steps']==80
        assert set(v['accuracy'])=={'32','48'}
        assert all(x['n']==256 and all(0<=x[k]<=1 for k in ('clean','noise')) for x in v['accuracy'].values())
        data[key]=v
    seeds=list(range(711,717) if T2 else range(701,707))
    assert set(data)=={(a,s) for a in ARM for s in seeds}
    avg=statistics.mean
    ar={a:{k:[avg([data[a,s]['accuracy'][d][k] for d in ('32','48')]) for s in seeds] for k in ('clean','noise')} for a in ARM}
    agg={a:{k:avg(v) for k,v in vals.items()} for a,vals in ar.items()}
    strongest_mem=None if T2 else max(('MEM1','MEMq'),key=lambda a:agg[a]['noise'])
    strongest_equal=None if T2 else max(('RR11','RRqq'),key=lambda a:agg[a]['noise'])
    checks=['RR11',strongest_mem,strongest_equal]
    candidate,clean_base='RRq1','RR11'
    if T2:
        checks=['MEMsham','MEMfixed','RRevent']
        candidate,clean_base='MEMevent','MEMfixed'
        strongest_mem=max(ARM,key=lambda a:agg[a]['noise'])
        strongest_equal=None
    def effect(a,b,k):
        pairs=[x-y for x,y in zip(ar[a][k],ar[b][k])]
        g=random.Random(3026)
        q=sorted(avg(g.choices(pairs,k=len(pairs))) for _ in range(10000))
        return dict(mean=avg(pairs),bootstrap95=[q[249],q[9749]],wins=sum(x>0 for x in pairs),per_seed=pairs)
    dx={b:effect(candidate,b,'noise') for b in sorted(set(ARM)-{candidate})}
    wins=sum(all(ar[candidate]['noise'][i]>ar[b]['noise'][i] for b in checks) for i in range(len(seeds)))
    clean=effect(candidate,clean_base,'clean')
    gate=all(dx[b]['mean']>=.05 for b in checks) and wins>=4 and clean['mean']>=-.02
    return dict(seeds=seeds,models=len(rows),parameters=3433,heldout_examples_per_arm_per_split=len(seeds)*2*256,accuracy=agg,
        accuracy_by_delay={a:{d:{k:avg([data[a,s]['accuracy'][d][k] for s in seeds]) for k in ('clean','noise')} for d in ('32','48')} for a in ARM},
        clean_minus_noisy={a:agg[a]['clean']-agg[a]['noise'] for a in ARM},primary_deltas=dx,clean_delta=clean,clean_baseline=clean_base,candidate=candidate,joint_wins=wins,
        strongest_mem=strongest_mem,strongest_equal=strongest_equal,go=gate,train_seconds_sum=sum(v['train_seconds'] for v in rows))

if __name__=='__main__':
    args=[x for x in sys.argv[1:] if x!='--t2']
    src=Path(args[0]) if args else ROOT/('raw_t2' if T2 else 'raw')
    print(json.dumps(summarize([json.loads(x) for p in sorted(src.glob('*.jsonl')) for x in p.read_text().splitlines()]),indent=2))
