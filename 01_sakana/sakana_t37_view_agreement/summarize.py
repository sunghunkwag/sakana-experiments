import numpy as np,json
from pathlib import Path
R=[json.loads(f.read_text()) for f in sorted(Path('raw').glob('*.json'))];assert [r['seed']for r in R]==list(range(1061,1067))
A=R[0]['arms'];D=[r['rows']for r in R]
X=np.array([[[t[a]['test']['loss']for a in A]for t in d]for d in D])
M=np.array([[[t[a]['test']['metrics']for a in A]for t in d]for d in D]).sum(axis=(0,1))
def G(x):
 z=x.mean(1);return 100*(z[:,6,None]-z)/z[:,6,None]
L=G(X[:,-8:]);E=G(X[:,:8]);d=L[:,0]-L[:,1];f=L[:,0]-L[:,3];m=L[:,0]-L[:,4];g=d-E[:,0]+E[:,1]
w=int(((d>0)&(f>0)&(m>0)).sum());b=np.random.default_rng(370).integers(0,6,(20000,6))
print(json.dumps(dict(arms=A,dev=R[0]['dev'],loss=[X[:,i:i+8].mean((0,1)).tolist()for i in (0,8,16)],d=[x.mean()for x in (d,f,m,g)],
 ci=[np.percentile(x[b].mean(1),[2.5,97.5]).tolist()for x in (d,f,m,g)],joint=w,
 metrics=M.tolist(),switched=sum(t['carry']['k']!=t['wipe']['k']for v in D for t in v),
 passed=bool(d.mean()>=2 and f.mean()>=2 and m.mean()>=2 and g.mean()>=1 and w>=5)),indent=2))
