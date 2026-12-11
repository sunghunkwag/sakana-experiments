from pathlib import Path
import numpy as np,json,sys
p=sys.argv[1]
R=[json.loads(f.read_text()) for f in sorted(Path(p).glob('*.json'))]
D=[r['rows']for r in R];A=R[0]['modes']
keys=D[0][0]['res']['raw']['cnt'].keys()
C={a:{k:sum(t['res'][a]['cnt'][k]for v in D for t in v)for k in keys}for a in A}
X=np.array([[[t['res'][a]['test']for a in A]for t in v]for v in D])
P=np.array([[t['parent']for t in v]for v in D])
if p=='pilot':
    d=np.array([[(t['ref']-t['shadow'],t['ref'])for t in v]for v in D])
    head=100*d[:,:,0].sum()/d[:,:,1].sum()
    diff=float(np.mean(d[:,:,0]>1.e-9)); gate=head>=2 and diff>=.10
    r=dict(headroom=head,changed=diff,gate=bool(gate),loss=X.mean((0,1)).tolist(),parent=P.mean(),counts=C,names=A)
else:
    def gain(x,p):return 100*(p.mean(1)[:,None]-x.mean(1))/p.mean(1)[:,None]
    L=gain(X[:,-8:],P[:,-8:]);E=gain(X[:,:8],P[:,:8])
    d1=L[:,4]-L[:,3];d2=L[:,4]-np.maximum(L[:,1],L[:,2]);gr=d1-(E[:,4]-E[:,3])
    boot=np.random.default_rng(331).integers(0,6,(20000,6));W=((d1>0)&(d2>0)).sum()
    r=dict(late_loss=X[:,-8:].mean((0,1)).tolist(),early_loss=X[:,:8].mean((0,1)).tolist(),late_gain=L.mean(0).tolist(),early_gain=E.mean(0).tolist(),
       diff=[d1.mean(),d2.mean(),gr.mean()],ci=[np.percentile(t[boot].mean(1),[2.5,97.5]).tolist() for t in (d1,d2,gr)],
       joint=int(W),passed=bool(d1.mean()>=2 and d2.mean()>=2 and gr.mean()>=1 and W>=5 and C['carry']['false']==0),counts=C,names=A)
print(json.dumps(r,indent=2))
