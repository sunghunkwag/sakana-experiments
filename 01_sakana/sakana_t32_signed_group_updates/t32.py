import sys,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
K=12; B=16; STEPS=15; EPS=30
ARMS=('carry','wipe','fixed','random','identity','oracle')
P=np.array(list(itertools.combinations(range(K),2)))
I,J=P.T
SIGN=np.array([1.,-1.])
BASE=[[(0,1,1),(2,3,-1),(4,5,1),(6,7,-1)],
      [(0,2,-1),(1,4,1),(3,5,-1),(6,8,1)],
      [(0,5,1),(1,6,-1),(2,7,1),(3,8,1)]]
def rng(seed,*tag): return np.random.default_rng(np.random.SeedSequence([seed,*tag]))
def build(seed,e,audit):
    r=rng(seed,e,1); q=int(r.integers(3)); phase=e//10 if audit else 0
    true=list(BASE[q])
    if phase==1:
        true=[true[0],(true[1][0],true[1][1],-true[1][2]),(9,10,1)]
    if phase==2:
        keep=[true[2]] if q!=2 else [true[0]]
        taken={k for t in keep for k in t[:2]}
        free=np.array(sorted(set(range(K))-taken))
        u=r.choice(free,4,replace=False)
        true=keep+[(min(u[0],u[1]),max(u[0],u[1]),-1),(min(u[2],u[3]),max(u[2],u[3]),1)]
    true=[tuple(map(int,i)) for i in true]
    w=r.normal(0,.58,K)
    for i,j,s in true:
        w[i]=r.choice([-1,1])*r.uniform(.3,1.07);w[j]=s*w[i]
    # make broken pairs matter: audit phase 2 increases heterogeneity in the free coordinates
    if phase==2:
        free=set(range(K))-{k for t in true for k in t[:2]}
        for i in free:w[i]*=1.25
    def sample(tag,n):
        g=rng(seed,e,tag); x=g.normal(size=(n,K))
        if audit:
            x=.83*x+.32*np.roll(x,1+q,axis=1)
            x*=g.uniform(.78,1.26,K)
            if phase==2:x*=np.where(g.random((n,1))<.18,1.65,.87)
        y=x@w+g.normal(0,.53,n)
        return x,y
    return q,phase,true,[sample(t,n) for t,n in [(2,26),(3,26),(4,B*STEPS),(5,160)]]
def evidence(x,y):
    return np.linalg.solve(x.T@x+4*np.eye(K),x.T@y)
def edge(a,b):
    d1=a[I,None]-a[J,None]*SIGN
    d2=b[I,None]-b[J,None]*SIGN
    mag=np.minimum(abs(a[I])+abs(b[I]),abs(a[J])+abs(b[J]))*.5
    close=np.exp(-np.maximum(0,.5*(d1*d1+d2*d2)-.035)/.19)
    return close*(.44+.56*np.clip(mag[:,None]/.48,0,1))
def groups(current,prior):
    key=.67*current+.33*prior
    out=[];used=set()
    for z in np.argsort(-key.ravel(),kind='stable'):
        p,s=divmod(int(z),2);i,j=map(int,P[p])
        if key[p,s]<.635:break
        if current[p,s]<.47 or i in used or j in used:continue
        out.append((i,j,int(SIGN[s])));used.update((i,j))
        if len(out)==4:break
    return out
def proj(g,G):
    z=g.copy()
    for i,j,s in G:
        t=(g[i]+s*g[j])*.5;z[i]=t;z[j]=s*t
    return z
def fit(s,G):
    (x,y),(xx,yy)=s;w=np.zeros(K)
    for k in range(STEPS):
        a=x[k*B:(k+1)*B];t=y[k*B:(k+1)*B]
        g=a.T@(a@w-t)/B
        w-=.16*proj(g,G)
    return float(np.mean((xx@w-yy)**2)/(.10+np.mean(yy*yy)))
def develop():
    sets=[[],*BASE,[[(i,i+1,s) for i in range(0,8,2)] for s in (-1,1)][0],
                  [(i,i+1,1) for i in range(0,8,2)]]
    perf=np.zeros((3,len(sets)))
    for seed in range(1007,1010):
        for e in range(12):
            q,_,_,d=build(seed,e,False)
            for j,s in enumerate(sets):perf[q,j]+=fit(d[2:],s)
    return [sets[i] for i in np.argmin(perf,axis=1)]
def once(seed,fixed):
    prior=np.full((3,len(P),2),.50);trace=[]
    for e in range(EPS):
        q,ph,true,d=build(seed,e,True)
        g=edge(evidence(*d[0]),evidence(*d[1]))
        a=groups(g,prior[q]);b=groups(g,np.full_like(g,.50))
        r=rng(seed,e,7); p=r.permutation(K); sig=r.choice([-1,1],len(a))
        random=[(min(int(p[2*k]),int(p[2*k+1])),max(int(p[2*k]),int(p[2*k+1])),int(s)) for k,s in enumerate(sig)]
        allg=[a,b,fixed[q],random,[],true]
        val=[fit(d[2:],v) for v in allg];pr=[len(set(v)&set(true)) for v in allg]
        trace.append(dict(q=q,ph=ph,gs=allg,loss=val,hit=pr,true=true))
        prior[q]=.76*prior[q]+.24*g
    return dict(seed=seed,names=ARMS,trace=trace,fixed=fixed)
def verify(root):
    g=np.arange(K,dtype=float)
    for G in BASE:
        p=np.stack([proj(v,G) for v in np.eye(K)])
        assert np.allclose(p,p.T) and np.allclose(p@p,p)
        assert np.allclose(proj(proj(g,G),G),proj(g,G))
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            b=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
if __name__=='__main__':
    verify(Path(sys.argv[1]));F=develop()
    for seed in map(int,sys.argv[3:]):
        assert 1011<=seed<=1016
        with (Path(sys.argv[2])/f'{seed}.json').open('x') as f:json.dump(once(seed,F),f,sort_keys=True,separators=(',',':'))
