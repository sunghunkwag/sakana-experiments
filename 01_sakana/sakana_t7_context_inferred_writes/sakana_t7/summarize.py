import collections,json,random,sys
from pathlib import Path
from statistics import mean
files=sorted(Path(sys.argv[1]).glob('*.json'))
runs=[json.loads(p.read_text()) for p in files]
assert [r['seed'] for r in runs]==list(range(761,767))
assert len({r['data_sha'] for r in runs})==1
def rates(r, arm):
    m=r['meta']; pred=r['outputs'][arm]
    assert len(m)==len(pred)==1344
    accept=[];reject=[];old=[];new=[];miss=[];false=[];pairs=collections.defaultdict(list)
    for (t,o,n,y,lag),(p,w) in zip(m,pred):
        hit=p==(n if y else o)
        (accept if y else reject).append(hit)
        if y: old.append(p==o); miss.append(w==0)
        else: new.append(p==n); false.append(w==1)
        pairs[t,o,n,lag].append(hit)
    assert all(len(v)==4 for v in pairs.values())
    return dict(recall=mean(accept+reject),accepted_recall=mean(accept),rejected_recall=mean(reject),old_on_accept=mean(old),new_on_reject=mean(new),missed_write=mean(miss),false_write=mean(false),quartet_all_correct=mean(all(v) for v in pairs.values()),paired_both=mean(b for v in pairs.values() for b in (all(v[:2]),all(v[2:]))))
scores={arm:[rates(r,arm) for r in runs] for arm in runs[0]['outputs']}
for r in runs: assert r['outputs']['oracle']==r['outputs']['equality']
avg={arm:{k:mean(s[k] for s in l) for k in l[0]} for arm,l in scores.items()}
comparisons={}
for arm in ('oracle','no_reset','late_sham','same_weight_no_reset'):
    d=[a['recall']-b['recall'] for a,b in zip(scores['learned'],scores[arm])]
    rng=random.Random(7191); bs=sorted(mean(rng.choices(d,k=6)) for _ in range(10000))
    comparisons[arm]=dict(delta=mean(d),ci95=[bs[250],bs[9749]],wins=sum(i>0 for i in d))
valid=sum(min(s['accepted_recall'],s['rejected_recall'])>=.8 for s in scores['oracle'])
transfer=sum(max(a['false_write'],a['missed_write'])<=.1 and (b['recall']-a['recall'])<=.05 for a,b in zip(scores['learned'],scores['oracle']))
joint=sum(a['recall']>max(b['recall'],c['recall']) for a,b,c in zip(scores['learned'],scores['no_reset'],scores['late_sham']))
promote=valid>=5 and transfer>=5 and joint>=5 and all(comparisons[k]['delta']>=.05 for k in ['no_reset','late_sham'])
print(json.dumps(dict(avg=avg,scores=scores,comparisons=comparisons,oracle_valid_seeds=valid,transfer_seeds=transfer,joint_win_seeds=joint,promote=promote,budget={k:runs[0][k] for k in ['memory_params','gate_params','updates','tokens','torch','data_sha']}),indent=2))
