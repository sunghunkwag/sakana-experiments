import numpy as np,json
from pathlib import Path
R=[json.loads(p.read_text())for p in sorted(Path('raw').glob('*.json'))];assert [p['seed']for p in R]==list(range(1041,1047))
A=R[0]['names'];D=[p['out']for p in R]
def a(k):return np.array([[[p[t]['audit'][k]for t in A]for p in d]for d in D])
x=a('loss')
def gain(x):
    z=x.mean(axis=1);return 100*(z[:,5,None]-z)/z[:,5,None]
L=gain(x[:,-8:]);E=gain(x[:,:8]);d1=L[:,0]-L[:,1];d2=L[:,0]-L[:,3];gr=d1-E[:,0]+E[:,1]
boot=np.random.default_rng(350).integers(0,6,(20000,6));w=int(((d1>0)&(d2>0)).sum())
j=dict(names=A, fixed=R[0]['frozen'],early_loss=x[:,:8].mean((0,1)).tolist(),late_loss=x[:,-8:].mean((0,1)).tolist(),late_gain=L.mean(0).tolist(),
       diff=[d1.mean(),d2.mean(),gr.mean()],ci=[np.percentile(p[boot].mean(1),[2.5,97.5]).tolist()for p in(d1,d2,gr)],joint=w,
       change=a('change')[:,-8:].mean((0,1)).tolist(),post=a('post')[:,-8:].mean((0,1)).tolist(),
       reseeds=a('reseeds').sum((0,1)).tolist(),hard=a('hard').sum((0,1)).tolist(),
       changes=sum(p['carry']['chosen']!=p['wipe']['chosen']for z in D for p in z),
       passed=bool(d1.mean()>=2 and d2.mean()>=2 and gr.mean()>=1 and w>=5 and L[:,0].mean()>0))
print(json.dumps(j,indent=2))
