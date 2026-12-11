import argparse,json,random,statistics
from pathlib import Path
ARMS=('SR','OR','SL','OL')
avg=statistics.mean
def load(path,arms):
    rows=[json.loads(s) for p in sorted(path.glob('*.jsonl')) for s in p.read_text().splitlines()]
    d={(r['seed'],r['arm']):r for r in rows}
    assert len(rows)==len(d)==6*len(arms)
    assert set(d)=={(s,a) for s in range(721,727) for a in arms}
    assert {x['params'] for x in rows}=={3561} and {x['updates'] for x in rows}=={240} and len({x['tokens_per_training_run'] for x in rows})==1
    return d
def stage1(p):
    seeds=range(721,727)
    d=load(p,ARMS)
    pairs={a:[avg(d[s,a]['accuracy'][k]['clean'] for k in ('4','8')) for s in seeds] for a in ARMS}
    gate=[a for a,v in pairs.items() if avg(v)>=.7 and sum(u>=.65 for u in v)>=5]
    def contrast(name,l,r):
        vals=[(avg(pairs[x][i] for x in l)-avg(pairs[x][i] for x in r)) for i in range(6)]
        rng=random.Random(721); q=sorted(avg(rng.choices(vals,k=6)) for _ in range(10000))
        return dict(name=name,mean=avg(vals),bootstrap95=[q[249],q[9749]],per_seed=vals)
    return dict(seeds=list(seeds),n_models=len(d),mean={k:avg(v) for k,v in pairs.items()},per_seed=pairs,
        mean_by_delay={a:{k:avg(d[s,a]['accuracy'][k]['clean'] for s in seeds) for k in ('4','8')} for a in ARMS},
        mean_training_pre_update_by_block={a:[avg(d[s,a]['train_acc_blocks'][i] for s in seeds) for i in range(3)] for a in ARMS},
        effects=[contrast('LTM readout vs raw',('SL','OL'),('SR','OR')),contrast('ordered vs shuffled',('OR','OL'),('SR','SL'))],
        advance=gate,params=3561,tokens=next(iter(d.values()))['tokens_per_training_run'])
def stage2(p,arms):
    if not arms: return {}
    d=load(p,arms)
    vals={a:{k:{m:avg(d[s,a]['accuracy'][k][m] for s in range(721,727)) for m in ('clean','periodic','burst','swap')} for k in ('32','48')} for a in arms}
    return dict(mean_by_delay=vals,mean={a:{m:avg(vals[a][k][m] for k in ('32','48')) for m in ('clean','periodic','burst','swap')} for a in arms})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--short',type=Path,default=Path('short'));p.add_argument('--long',type=Path);p.add_argument('--arms',action='store_true');s=p.parse_args()
    out=stage1(s.short)
    if s.arms: print(' '.join(out['advance']))
    else:
        if s.long: out['secondary']=stage2(s.long,out['advance'])
        print(json.dumps(out,indent=2))
