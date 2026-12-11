from pathlib import Path
import numpy as np,json
R=[json.loads(p.read_text()) for p in sorted(Path('raw').glob('*json'))]
assert [r['seed'] for r in R]==list(range(1001,1007))
A=R[0]['names'];x=np.array([[[p['res'][a]['loss'] for a in A]for p in r['tasks']] for r in R])
z=100*(x[:,:,5,None]-x)/x[:,:,5,None];L=z[:,-10:].mean(1);E=z[:,:10].mean(1)
d1=L[:,0]-L[:,1];d2=L[:,0]-L[:,2];grow=d1-(E[:,0]-E[:,1])
b=np.random.default_rng(311).integers(0,6,(20000,6))
def ci(d):return list(np.percentile(d[b].mean(1),[2.5,97.5]))
u=np.array([[[p['res'][a]['usage'] for a in A]for p in r['tasks']] for r in R])
print(json.dumps(dict(names=A,fixed=R[0]['fixed'],late_gain=L.mean(0).tolist(),early_gain=E.mean(0).tolist(),
  gains=L.tolist(),late_loss=x[:,-10:].mean((0,1)).tolist(),loss_early=x[:,:10].mean((0,1)).tolist(),diff=[d1.mean(),d2.mean(),grow.mean()],
  ci=[ci(t) for t in (d1,d2,grow)],joint=int(((d1>0)&(d2>0)).sum()),usage=u.sum((0,1)).tolist(),
  passed=bool(d1.mean()>=2 and d2.mean()>=2 and grow.mean()>=1 and ((d1>0)&(d2>0)).sum()>=5)),indent=2))
