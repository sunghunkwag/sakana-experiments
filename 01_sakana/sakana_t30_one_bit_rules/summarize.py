from pathlib import Path
import numpy as np,json
D=[json.loads(p.read_text()) for p in sorted(Path('raw').glob('*.json'))]
assert [d['seed'] for d in D]==list(range(991,997))
A=D[0]['names']
x=np.array([[[r['arms'][a]['counts'] for a in A[:5]]+r['static'] for r in d['trace']] for d in D])*100/256
L=x[:,-12:].mean(1); E=x[:,:12].mean(1)
carry=L[:,0]-L[:,1];dev=L[:,0]-L[:,4];growth=carry-E[:,0]+E[:,1]
draw=np.random.default_rng(300).integers(0,6,(20000,6))
def ci(x):return np.percentile(x[draw].mean(1),[2.5,97.5]).tolist()
z=dict(names=A,late=L.mean(0).tolist(),early=E.mean(0).tolist(),by_seed=L.tolist(),diff=[carry.mean(),dev.mean(),growth.mean()],
       ci=[ci(t) for t in (carry,dev,growth)],joint=int(((carry>0)&(dev>0)).sum()),menu=D[0]['menu'],
       nonparent=[sum(r['arms'][a]['ok'] for d in D for r in d['trace']) for a in A[:5]],
       distinct=[len({r['arms'][a]['choice'] for d in D for r in d['trace']}) for a in A[:5]],
       duplicate=[sum(8-r['arms'][a]['unique'] for d in D for r in d['trace']) for a in A[:5]],
       passed=bool(carry.mean()>=2 and dev.mean()>=2 and growth.mean()>=1 and L[:,0].mean()>=75 and ((carry>0)&(dev>0)).sum()>=5))
assert np.all(x[:,:,7]==50) and np.all(x[:,:,8]==100)
print(json.dumps(z,sort_keys=True,indent=2))
