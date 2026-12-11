import sys,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
from t21 import fixture,rng,T,D,STEPS
M=('carry','wipe','frozen','state','reverse','clock','random','fixed')
def train(seed,i,split,k):
    x,y=fixture(seed,i,9 if split==1 else 0)
    r=rng(seed,i,218+split)
    clean=x.copy();y0=y.copy()
    phase=np.zeros((T,STEPS),int)
    for j in range(T):
        a=int(r.integers(3,11));b=a+int(r.integers(4,11))
        phase[j,a:b]=1+(j%2)
        if split==1 and j%3==0:phase[j,21:]=2
    w=np.zeros((T,D,1));m=w.copy();s=w.copy();prev=np.ones((T,1,1))
    times=[]
    for u in range(STEPS):
        z=slice(u*16,u*16+16)
        a=x[:,z].copy(); b=y[:,z].copy()
        p=phase[:,u,None,None]
        # Change sample information content without changing the underlying task target.
        if (p==2).any():
            # Same feature/target memory pair remains; high curvature comes from upweighting examples.
            a=x[:,z].copy()
            amp=np.where(p==2,np.where(abs(a[:,:,:1])>1.,2.6,.55),1.)
            a*=amp;b*=amp
        e=(r.normal(size=b.shape) if not split else r.standard_t(3,size=b.shape))*(1.1+.3*split)
        b+=np.where(p==1,e,0.)
        h=a@w-b;g=a.transpose(0,2,1)@h/16
        m=.78*m+.22*g;s=.9*s+.1*g*g
        den=.28+np.sqrt(s)
        A=np.clip(g/den,-2,2); B=np.clip(1.45*m/den,-2,2)
        align=(g*m).sum(1,keepdims=True)/(np.linalg.norm(g,axis=1,keepdims=True)*np.linalg.norm(m,axis=1,keepdims=True)+1e-8)
        ratio=np.linalg.norm(g,axis=1,keepdims=True)/(np.linalg.norm(m,axis=1,keepdims=True)+.1)
        curv=(a*a).mean((1,2),keepdims=True)
        loss=(h*h).mean((1,2),keepdims=True)
        gates=[align>.78,ratio<2.15,curv<1.55,align>.88,loss<1.35*prev,(align>.67)&(curv<1.75)]
        prev=loss
        if k==0:q=np.ones((T,1,1),bool)
        elif k==1:q=np.zeros((T,1,1),bool)
        elif k in (2,3,4,5,6,7):q=gates[k-2]
        elif k==8:q=np.full((T,1,1),u%4<2)
        elif k==9:q=rng(seed,i,41,u).random((T,1,1))<.5
        else:q=~gates[k-10]
        w-=.13*np.where(q,A,B);times.append(float(q.mean()))
    def f(z):
        yy=y[:,z];return float(np.mean(np.mean((x[:,z]@w-yy)**2,axis=1)/(np.mean(yy**2,axis=1)+.05)))
    return [f(slice(-128,-64)),f(slice(-64,None)),float(np.mean(times))]
G=list(itertools.combinations(range(2,8),2))
def tables(s,split,num):
    return [np.array([train(s,i+split*177,split==1,k) for k in range(16)]) for i in range(num)]
def run(s,p):
    dev=tables(s,0,20);ev=tables(s,2 if p else 1,24 if p else 40)
    ref=min((0,1),key=lambda k:sum(a[k,0] for a in dev))
    nominal=100*np.mean([a[ref,1] for a in dev])
    def pick(a,js):
        b=min(js,key=lambda k:a[k,0])
        return b if a[b,0]<.995*a[ref,0] else ref
    def gain(a,k):return 100*(a[ref,1]-a[k,1])/a[ref,1]
    state=max(range(2,8),key=lambda k:sum(gain(a,k) for a in dev))
    fixed=max(G,key=lambda js:sum(gain(a,pick(a,js)) for a in dev))
    pg=np.mean([100*(a[ref,0]-a[2:8,0])/a[ref,0] for a in dev],axis=0).clip(-50,50)
    cs=pg*3;nn=np.ones(6)*3
    rows=[]
    for a in ev:
        c=tuple((np.argsort(-(cs/nn+6/np.sqrt(nn)),kind='stable')[:2]+2).tolist())
        w=tuple((np.argsort(-pg,kind='stable')[:2]+2).tolist())
        pairs={'carry':c,'wipe':w,'frozen':fixed}
        ids={k:pick(a,j) for k,j in pairs.items()}|dict(state=state,reverse=state+8,clock=8,random=9,fixed=ref)
        for j in c:
            cs[j-2]+=np.clip(100*(a[ref,0]-a[j,0])/a[ref,0],-50,50);nn[j-2]+=1
        rows.append(dict(scores=a.tolist(),ids=ids,values={m:gain(a,ids[m]) for m in M},oracle=max(gain(a,k) for k in range(2,8)),fail={m:sum(int(a[j,0]>=.995*a[ref,0]) for j in jj) for m,jj in pairs.items()}))
    return dict(seed=s,pilot=p,trace=rows,parent=ref,state=state)
if __name__=='__main__':
    root=Path(sys.argv[2]);p='--pilot' in sys.argv
    if not p:assert json.loads(Path('pilot_summary.json').read_text())['headroom']>=2
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            z=(d/f).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(z)).encode()+b'\x00'+z).hexdigest()==h
    with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
