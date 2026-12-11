from pathlib import Path
import numpy as np,json
R=[json.loads(p.read_text()) for p in sorted(Path('raw').glob('*.json'))]
assert [r['seed'] for r in R]==list(range(1011,1017))
D=[r['trace'] for r in R]; x=np.array([[t['loss']for t in d]for d in D])
G=np.array([[[len(v)for v in t['gs']]for t in d]for d in D])
H=np.array([[t['hit']for t in d]for d in D])
def gains(x):
    a=x.mean(axis=1);return 100*(a[:,4,None]-a)/a[:,4,None]
L=gains(x[:,-10:]);E=gains(x[:,:10]);c1=L[:,0]-L[:,1];c2=L[:,0]-L[:,2];grow=c1-(E[:,0]-E[:,1])
B=np.random.default_rng(321).integers(0,6,(20000,6))
ci=lambda a:np.percentile(a[B].mean(axis=1),[2.5,97.5]).tolist()
print(json.dumps(dict(arms=R[0]['names'],fixed=R[0]['fixed'],late_loss=x[:,-10:].mean((0,1)).tolist(),early_loss=x[:,:10].mean((0,1)).tolist(),
   late_gain=L.mean(0).tolist(),early_gain=E.mean(0).tolist(),diff=[c1.mean(),c2.mean(),grow.mean()], ci=[ci(v) for v in (c1,c2,grow)],
   late_groups=G[:,-10:].sum((0,1)).tolist(),late_true=H[:,-10:].sum((0,1)).tolist(),
   early_groups=G[:,:10].sum((0,1)).tolist(),early_true=H[:,:10].sum((0,1)).tolist(),
   joint=int(((c1>0)&(c2>0)).sum()),passed=bool(c1.mean()>=2 and c2.mean()>=2 and grow.mean()>=1 and L[:,0].mean()>0 and ((c1>0)&(c2>0)).sum()>=5)),indent=2))
