from pathlib import Path
import numpy as np,json
R=[json.loads(x.read_text())for x in sorted(Path('raw').glob('*.json'))];assert [r['seed']for r in R]==list(range(1081,1087))
A=R[0]['arms'];D=[r['rows']for r in R];X=np.array([[[t[a][3]['loss']for a in A]for t in w]for w in D])
def gain(x):
 z=x.mean(1);return 100*(z[:,5,None]-z)/z[:,5,None]
L=gain(X[:,-8:]);E=gain(X[:,:8]);a=L[:,0]-L[:,1];b=L[:,0]-L[:,2];c=L[:,0];g=a-E[:,0]+E[:,1];j=int(((a>0)&(b>0)&(c>0)).sum())
B=np.random.default_rng(390).integers(0,6,(20000,6))
print(json.dumps(dict(arms=A,dev=R[0]['dev'],phases=[X[:,i:i+8].mean((0,1)).tolist() for i in [0,8,16]],diff=[q.mean() for q in (a,b,c,g)],
 ci=[np.percentile(q[B].mean(1),[2.5,97.5]).tolist()for q in(a,b,c,g)],joint=j,passed=bool(j>=5 and min(a.mean(),b.mean(),c.mean())>=2 and g.mean()>=1),
 change=sum(p['carry'][0]!=p['wipe'][0]for w in D for p in w),clips=[sum(t[k][3]['clips']for w in D for t in w)for k in A],
 diag=[np.mean([t['carry'][3]['diag']for w in D for t in w[i:i+8]],0).tolist()for i in [0,8,16]]),indent=2))
