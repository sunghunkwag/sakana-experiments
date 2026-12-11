from pathlib import Path
import json,numpy as np
R=[json.loads(p.read_text())for p in sorted(Path('raw').glob('*.json'))]
assert [r['seed']for r in R]==list(range(1031,1037))
A=R[0]['names'];D=[[p['arm']for p in r['trace']]for r in R]
X=np.array([[[p[a]['test']['loss']for a in A]for p in ds]for ds in D])
def g(x):
    z=x.mean(1);return 100*(z[:,4,None]-z)/z[:,4,None]
L=g(X[:,-8:]);E=g(X[:,:8]);d1=L[:,0]-L[:,1];d2=L[:,0]-L[:,3];grow=d1-(E[:,0]-E[:,1]);W=int(((d1>0)&(d2>0)).sum())
B=np.random.default_rng(340).integers(0,6,(20000,6))
C={}
for a in A:
    Q=[p[a]for ds in D for p in ds];C[a]={k:sum(q['test'][k]for q in Q)for k in Q[0]['test']if k!='loss'}
    C[a]['val_fits']=sum(len(q['val'])for q in Q);C[a]['val_extra']=sum(v['extra']for q in Q for v in q['val'])
    C[a]['chose']=np.bincount([q['chosen']+1 for q in Q],minlength=11).tolist()
print(json.dumps(dict(names=A,frozen=R[0]['fixed'],late_loss=X[:,-8:].mean((0,1)).tolist(),early_loss=X[:,:8].mean((0,1)).tolist(),
 late_gain=L.mean(0).tolist(),diff=[d1.mean(),d2.mean(),grow.mean()], ci=[np.percentile(z[B].mean(1),[2.5,97.5]).tolist()for z in (d1,d2,grow)],
 joint=W,passed=bool(d1.mean()>=2 and d2.mean()>=2 and grow.mean()>=1 and W>=5),counts=C),indent=2))
