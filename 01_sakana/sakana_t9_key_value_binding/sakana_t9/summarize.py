import json,sys,random
from pathlib import Path
from statistics import mean
runs=[json.loads((Path(sys.argv[1])/f'{s}.json').read_text()) for s in range(781,787)]
scores={}
for arm in runs[0]['raw']['3']['pred']:
  scores[arm]=[]
  for r in runs:
    tmp={}
    for k,d in r['raw'].items():
      assert len(d['gold'])==len(d['pred'][arm])==512
      allhit=[];hit=[];updated=[];same=[];stale=[];other=[]
      for gold,old,chg,p in zip(d['gold'],d['old'],d['changed'],d['pred'][arm]):
        allhit.append(p==gold)
        for a,b,c,j in zip(gold,old,chg,p):
          hit.append(a==j)
          (updated if c else same).append(a==j)
          if c:stale.append(j==b)
          other.append(j!=a and j in gold)
      tmp[k]=dict(acc=mean(hit),within_all=mean(allhit),updated=mean(updated),unchanged=mean(same),stale_when_changed=mean(stale),wrong_other_live=mean(other))
    scores[arm].append(tmp)
macro=lambda s:mean(s[k]['acc'] for k in ('4','5'))
assert all(macro(s)==1 for s in scores['oracle'])
avg={arm:{k:{v:mean(s[k][v] for s in group) for v in group[0][k]} for k in group[0]} for arm,group in scores.items()}
comp={}
for arm,group in scores.items():
  d=[macro(x)-macro(y) for x,y in zip(scores['bound'],group)]
  rng=random.Random(34341);bs=sorted(mean(rng.choices(d,k=6)) for _ in range(10000))
  comp[arm]=dict(delta=mean(d),wins=sum(p>0 for p in d),ci95=[bs[250],bs[9749]])
joint=sum(macro(b)>max(macro(u),macro(s)) for b,u,s in zip(scores['bound'],scores['unbound'],scores['scrambled']))
gate=dict(bound_macro=mean(macro(s) for s in scores['bound']),joint=joint)
gate.update(binding=gate['bound_macro']>=.5 and joint>=5 and all(comp[k]['delta']>=.05 for k in ('unbound','scrambled')),cmm_increment=comp['fixed']['delta']>=.05 and comp['fixed']['wins']>=5)
print(json.dumps(dict(avg=avg,scores=scores,comp=comp,gate=gate,budget={k:runs[0][k] for k in ('params','updates','training_input_positions','torch')}),indent=2))
