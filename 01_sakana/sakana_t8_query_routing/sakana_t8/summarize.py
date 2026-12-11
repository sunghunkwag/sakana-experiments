import json,random,sys
from pathlib import Path
from statistics import mean
r=[json.loads((Path(sys.argv[1])/f'{s}.json').read_text()) for s in range(771,777)]
arm_scores={}
for a in r[0]['raw']['3']['pred']:
    arm_scores[a]=[]
    for rr in r:
        result={}
        for k,d in rr['raw'].items():
            ys=d['gold']; ps=d['pred'][a]; assert len(ys)==len(ps)==512
            assert all(len(y)==len(p)==int(k) for y,p in zip(ys,ps))
            result[k]=dict(acc=mean(i==j for y,p in zip(ys,ps) for i,j in zip(y,p)),
              wrong_stored_value=mean(j!=i and j in y for y,p in zip(ys,ps) for i,j in zip(y,p)),
              wrong_outside_memory=mean(j not in y for y,p in zip(ys,ps) for j in p),
              all_queries_correct=mean(p==y for y,p in zip(ys,ps)))
        arm_scores[a].append(result)
assert all(s[k]['acc']==1 for s in arm_scores['oracle'] for k in ('3','4','5'))
def ood(s):return mean(s[k]['acc'] for k in ('4','5'))
avg={a:{k:{v:mean(s[k][v] for s in vals) for v in vals[0][k]} for k in vals[0]} for a,vals in arm_scores.items()}
comparisons={}
for a in ('mean','wrong','last'):
    d=[ood(s)-ood(c) for s,c in zip(arm_scores['route'],arm_scores[a])]
    rng=random.Random(17643)
    bs=sorted(mean(rng.choices(d,k=6)) for _ in range(10000))
    comparisons[a]=dict(delta=mean(d),ci95=[bs[250],bs[9749]],wins=sum(x>0 for x in d))
gate=dict(id_seeds=sum(s['3']['acc']>=.7 for s in arm_scores['route']),macro_ood=mean(ood(s) for s in arm_scores['route']))
gate['promotion']=gate['id_seeds']>=5 and gate['macro_ood']>=.5 and comparisons['mean']['delta']>=.05 and comparisons['mean']['wins']>=5 and comparisons['wrong']['delta']>=.05
print(json.dumps(dict(avg=avg,scores=arm_scores,comparisons=comparisons,gate=gate,budget={k:r[0][k] for k in ('params','updates','training_input_positions','torch')}),indent=2))
