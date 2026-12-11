import json,statistics,random,sys
from pathlib import Path
avg=statistics.mean
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('raw')
rows=[json.loads(s) for f in sorted(p.glob('*.jsonl')) for s in f.read_text().splitlines()]
seeds=list(range(751,757)); modes=('reopen','partial','sham'); delays=('32','48')
rows_by={(r['seed'],r['arm']):r for r in rows}
assert len(rows)==len(rows_by)==18
assert {(r['params'],r['updates']) for r in rows}=={(3561,240)} and len({r['tokens'] for r in rows})==1
assert set(rows_by)=={(s,m) for s in seeds for m in modes}
keys=tuple(rows[0]['accuracy']['32'])
for row in rows:
    assert set(row['accuracy'])==set(delays)
    for d in delays:
        z=row['accuracy'][d]
        assert set(z)==set(keys) and all(0<=v<=1 and 256*v==int(256*v) for v in z.values())
        assert z['double_clean_old']+z['double_clean_correct']<=1 and z['double_noisy_old']+z['double_noisy_correct']<=1
        assert z['single_clean_old']==z['single_clean_correct'] and z['single_noisy_old']==z['single_noisy_correct']
pert={m:{k:[avg(rows_by[s,m]['accuracy'][d][k] for d in delays) for s in seeds] for k in keys} for m in modes}
mean={m:{k:avg(v) for k,v in kx.items()} for m,kx in pert.items()}
for _, scores in mean.items():scores['double_noisy_other']=1-scores['double_noisy_correct']-scores['double_noisy_old']
def delta(k,b):
    v=[a-y for a,y in zip(pert['partial'][k],pert[b][k])]
    g=random.Random(751)
    bts=sorted(avg(g.choices(v,k=6)) for _ in range(10000))
    return dict(mean=avg(v),interval95=[bts[249],bts[9749]],per_seed=v)
key='double_noisy_correct'; single='single_noisy_correct'; old='double_noisy_old'
paired={base:{k:delta(k,base) for k in (key,single,old)} for base in ('reopen','sham')}
wins=sum(x>y and x>z for x,y,z in zip(pert['partial'][key],pert['reopen'][key],pert['sham'][key]))
stable=sum(x>=.65 and y>=.65 for x,y in zip(pert['partial'][key],pert['partial'][single]))
gate=all(b[key]['mean']>=.05 for b in paired.values()) and wins>=5 and paired['reopen'][single]['mean']>=-.02 and min(mean['partial'][key],mean['partial'][single])>=.7 and stable>=5
print(json.dumps(dict(seeds=seeds,models=len(rows),training_token_positions=rows[0]['tokens'],mean=mean,per_seed=pert,paired_vs=paired,joint_wins=wins,joint_seed_threshold_count=stable,gate=gate),indent=2))
