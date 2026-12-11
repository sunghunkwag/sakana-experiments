import sys,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
from t21 import train,fixture,rng
P=(((0,0,0,5,0),(2,3,2,1,2)),((0,2,2,5,1),(3,0,3,0,2)),((2,1,0,2,1),(0,3,3,1,2)),((2,0,1,3,0),(3,3,0,2,2)))
M=tuple(k for k in itertools.product(range(2),repeat=3) if 0<sum(k)<3)
PAIR=list(itertools.combinations(range(6),2))
MODES=('carry','wipe','shuffled','random','frozen')
def rows(seed,split,n):
    out=[]
    for i in range(n):
        j=i%4;t=i+split*127
        f=fixture(seed,t,9 if split==1 else 0)
        x,y=f
        cov=np.mean(x[:,:64].transpose(0,2,1)@x[:,:64],axis=0)/64
        off=cov-np.diag(np.diag(cov))
        # raw calibration statistic; neither task labels nor hidden fixture recipes enter it
        cond=float(np.linalg.norm(off)/(np.linalg.norm(cov)+1e-8))
        a,b=P[j]; donor=(a,b)
        c=[(donor[u][0],donor[w][1],donor[v][2],donor[v][3],donor[w][4]) for u,v,w in M]
        assert len(set([a,b,*c]))==8
        R=[train(z,f)[:2] for z in [a,b,*c]]
        pv=int(np.argmin([x[0] for x in R[:2]]))
        base=R[pv]
        scores=np.array(R)
        rel=(np.array(base)-scores)/np.array(base)
        out.append(dict(j=j,cond=cond,parent=[a,b],child=c,ps=pv,val=rel[2:,0].tolist(),test=rel[2:,1].tolist()))
    return out
def choose(r,ij):
    x=max(ij,key=lambda j:r['val'][j])
    return x if r['val'][x]>.005 else -1
def score(r,ij):
    x=choose(r,ij)
    return r['test'][x] if x>=0 else 0.
def run(seed,pilot):
    dv=rows(seed,0,24);ev=rows(seed,2 if pilot else 1,24 if pilot else 40)
    # median of pooled informative covariance scores is dev-only.
    lim=float(np.median([r['cond'] for r in dv]))
    ctx=lambda r:int(r['cond']>lim)
    state={};fixed={}
    for j in range(4):
      for q in range(2):
        ds=[r for r in dv if r['j']==j and ctx(r)==q] or [r for r in dv if r['j']==j]
        fixed[j,q]=max(PAIR,key=lambda p:sum(score(r,p) for r in ds))
        stats=np.zeros((3,2));count=np.zeros((3,2))
        for r in ds:
          for k in range(6):
           for s,z in enumerate(M[k]):
            stats[s,z]+=float(np.clip(r['val'][k],-.6,.6));count[s,z]+=1
        state[j,q]=(stats,count)
    mem={m:{k:(s.copy(),n.copy()) for k,(s,n) in state.items()} for m in ('carry','shuffled')}
    perm=rng(seed,553,0).permutation(len(ev))
    out=[]
    for i,r in enumerate(ev):
      j=r['j'];q=ctx(r);line=dict(r,context=q,arms={},oracle=max(score(r,p) for p in PAIR))
      for m in MODES:
        if m=='frozen':ij=fixed[j,q]
        elif m=='random':ij=tuple(sorted(rng(seed,551,i).choice(6,2,replace=False).tolist()))
        else:
          u=ctx(ev[perm[i]]) if m=='shuffled' else q
          S,N=mem[m][j,u] if m in mem else state[j,u]
          val=S/(N+3)+.18/np.sqrt(N+3)
          ij=tuple(sorted(sorted(range(6),key=lambda k:-sum(val[s,z] for s,z in enumerate(M[k])))[:2]))
          if m in mem:
           for k in ij:
            for s,z in enumerate(M[k]):
             S[s,z]+=float(np.clip(r['val'][k],-.6,.6));N[s,z]+=1
        line['arms'][m]=dict(pair=ij,choice=choose(r,ij),gain=score(r,ij),fits=4,failed=sum(r['val'][k]<=.005 for k in ij))
      out.append(line)
    return dict(seed=seed,pilot=pilot,dev=dv,trace=out,threshold=lim)
if __name__=='__main__':
    roots=Path(sys.argv[2]);p='--pilot' in sys.argv
    if not p:assert json.loads(Path('pilot_summary.json').read_text())['headroom']>=2
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=roots/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            z=(d/f).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(z)).encode()+b'\x00'+z).hexdigest()==h
    with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
