import json
from pathlib import Path
import numpy as np
raw=[json.loads(p.read_text()) for p in sorted(Path('raw').glob('*.json'))]
assert len(raw)==6 and [r['seed'] for r in raw]==list(range(981,987))
R=[r['epochs'] for r in raw]
loss=np.array([[e['loss'] for e in es] for es in R])
imp=100*(loss[:,:,5,None]-loss)/loss[:,:,5,None]
late=imp[:,-4:].mean(1);early=imp[:,:4].mean(1)
c1=late[:,0]-late[:,1];c2=late[:,0]-late[:,2];g=c1-(early[:,0]-early[:,1])
draw=np.random.default_rng(290).integers(0,6,size=(20000,6))
def ci(x): return np.percentile(x[draw].mean(1),[2.5,97.5]).tolist()
d=dict(dev_scores=raw[0]['dev_scores'],anchor=raw[0]['anchor'],late_points=late.mean(0).tolist(),early_points=early.mean(0).tolist(),
       late_loss=loss[:,-4:].mean((0,1)).tolist(),by_seed=late.tolist(),cf_carry_minus_latest=float(c1.mean()),cf_carry_minus_copy=float(c2.mean()),
       growth=float(g.mean()),intervals=[ci(x) for x in (c1,c2,g)],joint_wins=int(((c1>0)&(c2>0)).sum()),
       passed=bool(c1.mean()>=2 and c2.mean()>=2 and g.mean()>=1 and ((c1>0)&(c2>0)).sum()>=5 and late[:,0].mean()>0),
       accept=[sum(e['fit'][a]['accept'] for es in R for e in es) for a in range(4)],
       supports=[len({tuple(e['fit'][a]['ix']) for es in R for e in es}) for a in range(4)],
       teacher_counts=np.bincount([e['teach'] for es in R for e in es],minlength=7).tolist(),
       probe_votes=np.array([e['vote'] for es in R for e in es]).sum(0).tolist(),
       imit=[[float(np.mean([e['fit'][a][k] for es in R for e in es])) for k in ('cf_mse','copy_mse')] for a in range(4)],
       ungated_late_loss=[float(np.mean([e['fit'][a]['ungated'] for es in R for e in es[-4:]])) for a in range(4)])
print(json.dumps(d,indent=2,sort_keys=True))
