import numpy as np,json
from pathlib import Path
R=[json.loads(f.read_text())for f in sorted(Path('raw').glob('*.json'))];assert [r['seed']for r in R]==list(range(1071,1077))
A=R[0]['arms'];D=[r['out']for r in R]
x=np.array([[[p[a][3]for a in A]for p in q]for q in D]);L=x[:,:,:,0]
def g(v):
 z=v.mean(1);return 100*(z[:,3,None]-z)/z[:,3,None]
a=g(L[:,-8:]);b=g(L[:,:8]);d=a[:,0]-a[:,1];m=a[:,0]-a[:,7];gr=d-b[:,0]+b[:,1];j=int(((d>0)&(m>0)).sum()); B=np.random.default_rng(380).integers(0,6,(20000,6))
print(json.dumps(dict(arms=A,frozen=R[0]['frozen'],phases=[L[:,e:e+8].mean((0,1)).tolist()for e in (0,8,16)],
 clamps=x[:,:,:,1].sum((0,1)).astype(int).tolist(),gain=a.mean(0).tolist(),
 dif=[z.mean()for z in (d,m,gr)],ci=[np.percentile(z[B].mean(1),[2.5,97.5]).tolist()for z in(d,m,gr)],
 joint=j,changed=sum(y['carry'][0]!=y['wipe'][0]for z in D for y in z),passed=bool(d.mean()>=2 and m.mean()>=2 and gr.mean()>=1 and j>=5 and a[:,0].mean()>a[:,2].mean())),indent=2))
