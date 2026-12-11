import json,sys,hashlib,subprocess
from pathlib import Path
import numpy as np
D=9;C=4;STEPS=40
NAMES=('ce','quadratic','load_kl','capacity_hinge','peak4','confidence','hinge_conf','kl_conf','quad_hinge')
M=('carry','wipe','random','fixed','none','quadratic')
def rng(*seed):return np.random.default_rng(np.random.SeedSequence(seed))
def fixture(s,i,split):
    r=rng(s,i,split)
    cap=(.29,.38)[i%2]; kind=(i//2)%3
    prior=np.array([[.25,.25,.25,.25],[.54,.19,.16,.11],[.42,.37,.13,.08]][kind]);prior=r.permutation(prior)
    codes=r.normal(size=(4,D-1)); codes/=np.linalg.norm(codes,axis=1,keepdims=True)
    mix=r.uniform(.75,1.45,(1,D-1))
    def draw(n,audit):
        h=r.choice(4,n,p=prior if not audit or not split else .77*prior+.23/4)
        x=codes[h]*1.5+r.normal(scale=.87,size=(n,D-1))
        if split:
            x*=mix
            x+=r.standard_t(4,x.shape)*.16
            if audit:x[:,0:2]+=r.normal(.36,.17,(n,2))
        if not audit:
            flips=r.random(n)<(.05+.07*kind)
            h=np.where(flips,r.integers(4,size=n),h)
        return np.c_[x,np.ones(n)],h
    return draw(640,False),draw(192,True),draw(256,True),cap,kind
def fit(f,j):
    (x,y),val,test,cap,_=f
    W=np.zeros((D,C));eye=np.eye(C)
    for t in range(STEPS):
        xx=x[16*t:16*t+16];yy=y[16*t:16*t+16]
        z=xx@W;p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        l=p.mean(0,keepdims=True)
        quad=8*(l-.25)
        kl=np.log(4*l+1e-8)+1
        hinge=18*np.maximum(l-cap,0.)
        peak=128*(l-.25)**3
        confidence=np.log(p+1e-8)+1
        terms=[0*quad,quad,kl,hinge,peak,confidence,hinge+.28*confidence,kl+.28*confidence,.5*(quad+hinge)]
        a=terms[j]
        g=p-eye[yy]+.75*p*(a-(a*p).sum(1,keepdims=True))
        W-=.23*(xx.T@g)/len(xx)
    def evaluate(split):
        a,y=split;p=(a@W).argmax(1)
        err=np.mean(p!=y)
        over=np.maximum(np.bincount(p,minlength=4)/len(y)-cap,0).sum()
        return [float(err+1.1*over),float(err),float(over)]
    return [evaluate(val),evaluate(test)]
def score(s,stage,n):
    return [dict(c=i%2,kind=(i//2)%3,all=[fit(fixture(s,i+stage*174,int(stage==1)),j) for j in range(len(NAMES))]) for i in range(n)]
def run(s,p):
    dev=score(s,0,24);eva=score(s,2 if p else 1,24 if p else 48)
    p0={};states={};fixed={}
    for c in (0,1):
        R=np.asarray([d['all'] for d in dev if d['c']==c])
        f=int(R[:,:,0,0].mean(0).argmin());fixed[c]=f
        u=(R[:,f:f+1,0,0]-R[:,:,0,0]).mean(0)
        p0[c]=u;states[c]=(u.copy()*3,np.full(len(NAMES),3.))
    out=[]
    for i,r in enumerate(eva):
        c=r['c'];r0=np.asarray(r['all']); f=fixed[c];s0,n=states[c]
        acts=[j for j in range(len(NAMES)) if j!=f]
        pair={'carry':sorted(acts,key=lambda j:-(s0[j]/n[j]+.12/np.sqrt(n[j])))[:2],
             'wipe':sorted(acts,key=lambda j:-p0[c][j])[:2],
             'random':rng(s,i,401).choice(acts,size=2,replace=False).tolist()}
        line=dict(r,arms={},oracle=float(min(x[1,0] for x in r0)))
        for k in M:
            ids=pair.get(k,[]);choice=f if k!='none' and k!='quadratic' else 0 if k=='none' else 1
            fail=0
            if ids:
                j=min(ids,key=lambda j:r0[j,0,0]);choice=j if r0[f,0,0]-r0[j,0,0]>.0025 else f
                fail=sum(int(r0[f,0,0]-r0[j,0,0]<=.0025) for j in ids)
            if k=='carry':
                for j in ids:s0[j]+=r0[f,0,0]-r0[j,0,0];n[j]+=1
            line['arms'][k]=dict(choice=choice,proposals=ids,metrics=r0[choice,1].tolist(),fits=1+len(ids),failed=fail)
        out.append(line)
    return dict(seed=s,pilot=p,trace=out,names=NAMES,fixed=fixed)
if __name__=='__main__':
    root=Path(sys.argv[2]);p='--pilot' in sys.argv
    if not p:assert json.loads(Path('pilot_summary.json').read_text())['headroom']>=2
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            z=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(z)).encode()+b'\x00'+z).hexdigest()==h
    with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
