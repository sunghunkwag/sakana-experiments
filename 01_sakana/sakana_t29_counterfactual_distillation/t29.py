import json, sys, hashlib, subprocess
from pathlib import Path
import numpy as np
from base_fixture import rng, fixture, T,D,STEPS
NAMES=('carry_cf','latest_cf','carry_copy','latest_copy','last_teacher','anchor','sgd')
def feats(g,m,s,u,w):
    n=g/(.25+np.sqrt(s))
    return np.concatenate([g,m,n,u,w,n*(g*m<0),n*(g*m>=0),m/(.25+np.sqrt(s)),n/(1+abs(w))],axis=-1)
def teachers(i,F):
    g,m,n,u,w,no,ok,mn,nw=np.moveaxis(F,-1,0)
    a=[g,n,.55*n+.45*mn,np.where(no!=0,n,.55*n+.45*mn),
       np.where(abs(g)>abs(m)*2,n,.35*g+.65*m),.85*n+.15*u,
       np.where(abs(w)>.45,nw,np.where(no!=0,.65*n,.8*n+.2*mn))][i]
    return np.clip(a[...,None],-2,2)
def run(rule,f,trace=False,pseed=None,compare=None):
    x,y=f
    w=np.zeros((T,D,1));m=w.copy();s=w.copy();u=w.copy()
    ff=[];rr=[];zz=[];vote=[];copies=[]
    if trace: # independent rows for counterfactual labeling; raw proposed updates are never executed here
        px,py=fixture(pseed[0],pseed[1],1)
    for k in range(STEPS):
        i=k*16
        xx=x[:,i:i+16]; yy=y[:,i:i+16]
        g=xx.transpose(0,2,1)@(xx@w-yy)/16
        m=.78*m+.22*g;s=.89*s+.11*g*g
        F=feats(g,m,s,u,w)
        if isinstance(rule,int): a=teachers(rule,F)
        else:
            a=np.clip(teachers(rule[0],F)+(F@rule[1])[...,None],-2,2)
        if trace:
            alt=teachers(compare,F)
            pp=px[:,i:i+16];qq=py[:,i:i+16]
            la=np.mean((pp@(w-.12*a)-qq)**2,axis=1)
            lb=np.mean((pp@(w-.12*alt)-qq)**2,axis=1)
            use=(lb+1.e-9<la)
            ff.append(F.reshape(-1,F.shape[-1])); rr.append((alt-a).ravel())
            zz.append(((alt-a)*use[:,None,:]).ravel())
            vote.extend(use[:,0].tolist()); copies.extend(np.any(abs(alt-a)>1.e-9,axis=(1,2)).tolist())
        u=a;w=w-.12*u
    if trace:
        return (np.concatenate(ff),np.concatenate(zz),np.concatenate(rr)), [int(sum(vote)),int(sum(copies)),len(vote)]
    def loss(lo,hi):
        yy=y[:,lo:hi]
        return float(np.mean(np.mean(((x[:,lo:hi]@w)-yy)**2,axis=1)/(np.mean(yy**2,axis=1)+.05)))
    return loss(-128,-64),loss(-64,None)
def sample(history,seed,e):
    pieces=[]
    for a in range(len(history)):
        bank=history[-(a+1)]; npick=480//len(history)+(a<480%len(history))
        idx=rng(seed,e,a,140).choice(len(bank[0]),size=npick,replace=False)
        pieces.append(tuple(ar[idx] for ar in bank))
    return tuple(np.concatenate(ar) for ar in zip(*pieces))
def regression(X,y):
    count=len(X)
    scale=np.maximum((np.mean(X**2,axis=0))**.5,.03)
    X=X/scale
    A=X.T@X/count;b=X.T@y/count
    bfull=np.linalg.solve(A+.025*np.eye(A.shape[0]),b)
    ix=np.sort(np.argsort(-abs(bfull),kind='stable')[:3]); w=np.zeros(len(bfull))
    w[ix]=np.linalg.solve(A[np.ix_(ix,ix)]+.025*np.eye(3),b[ix])
    return w/scale,ix.tolist()
def one(seed,anchor):
    hist=[];epochs=[]
    for e in range(12):
        f=fixture(seed,100+e,0)
        cand=[run(t,f)[0] for t in range(7)]
        teach=int(np.argmin(cand))
        bank,vote=run(anchor,fixture(seed,200+e,0),True,(seed,300+e),teach)
        hist.append(bank)
        gate=fixture(seed,400+e,1); audit=fixture(seed,500+e,9)
        ga=run(anchor,gate)[0]; aa=run(anchor,audit)[1]
        rec={'loss':[None]*4+[run(teach,audit)[1],aa,run(0,audit)[1]],'teach':teach,'validation':cand,'vote':vote,'fit':[]}
        for j,(breadth,col) in enumerate(((6,1),(1,1),(6,2),(1,2))):
            rows=sample(hist[-breadth:],seed,e); X=rows[0]; w,ix=regression(X,rows[col])
            check=run((anchor,w),gate)[0]; accept=check<.995*ga
            score=run((anchor,w),audit)[1]
            # Imitation diagnostic on a separate trajectory, disjoint from gate/audit.
            diag,_=run(anchor,fixture(seed,600+e,0),True,(seed,700+e),teach)
            pred=diag[0]@w
            rec['fit'].append(dict(w=w.tolist(),ix=ix,accept=bool(accept),valid=check,ungated=score,
                                   cf_mse=float(np.mean((pred-diag[1])**2)),copy_mse=float(np.mean((pred-diag[2])**2))))
            rec['loss'][j]=score if accept else aa
        epochs.append(rec)
    return {'seed':seed,'anchor':anchor,'epochs':epochs}
def check(p):
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        root=p/k
        assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            data=(root/f).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()==h
if __name__=='__main__':
    check(Path(sys.argv[1]))
    scores=[float(np.mean([run(i,fixture(s,e,0))[0] for s in (977,978,979) for e in (74,75)])) for i in range(7)]
    anchor=int(np.argmin(scores)); seed=int(sys.argv[2])
    assert seed in range(981,987)
    out=one(seed,anchor);out['dev_scores']=scores
    with Path(sys.argv[3]).open('x') as f:json.dump(out,f,separators=(',',':'),sort_keys=True)
