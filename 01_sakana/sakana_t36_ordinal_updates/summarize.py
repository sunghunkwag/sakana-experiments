import numpy as np,json
from pathlib import Path
R=[json.loads(p.read_text())for p in sorted(Path('raw').glob('*.json'))];assert [q['seed'] for q in R]==list(range(1051,1057))
D=[q['out']for q in R];A=R[0]['arms']
def mat(k):return np.array([[[t[a]['result'][k]for a in A]for t in d]for d in D])
x=mat('acc')*100;y=mat('mse')
l=x[:,-8:].mean(1);e=x[:,:8].mean(1)
d1=l[:,0]-l[:,1];d2=l[:,0]-l[:,3];gr=d1-e[:,0]+e[:,1];b=np.random.default_rng(360).integers(0,6,(20000,6))
m=y[:,-8:].mean((0,1));W=int(((d1>0)&(d2>0)).sum())
print(json.dumps(dict(arms=A,fixed=R[0]['fixed'],acc=[x[:,i:i+8].mean((0,1)).tolist()for i in (0,8,16)],
  mse=[y[:,i:i+8].mean((0,1)).tolist()for i in (0,8,16)],tie=[mat('tie')[:,i:i+8,0].mean()for i in (0,8,16)],
  folds=[mat('fold')[:,i:i+8,0].sum().item()for i in (0,8,16)],diff=[d1.mean(),d2.mean(),gr.mean()],
  ci=[np.percentile(k[b].mean(1),[2.5,97.5]).tolist()for k in(d1,d2,gr)],joint=W,
  different=sum(t['carry']['chosen']!=t['wipe']['chosen']for d in D for t in d),
  passed=bool(W>=5 and d1.mean()>=2 and d2.mean()>=2 and gr.mean()>=1 and m[0]<=1.10*m[3])),indent=2))
