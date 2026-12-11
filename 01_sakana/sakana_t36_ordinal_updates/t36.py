import sys,json,subprocess,hashlib
from pathlib import Path
import numpy as np
D=8;N=22;STEPS=20;E=24;L=96
AA=('carry','wipe','cyclic','fixed','scale','rank','ordinal','oracle')
I,J=np.triu_indices(N,1);U,V=np.triu_indices(L,1)
def r(s,*t):return np.random.default_rng(np.random.SeedSequence([s,*t]))
def rank(a):
    z=np.sign(a[:,None]-a[None,:])
    return z.sum(1)/len(a)
def fixture(s,e,tag,audit):
    q=int(r(s,e,3).integers(3));g=r(s,e,tag);p=e//8 if audit else 0
    w=g.normal(0,1,D);w/=np.linalg.norm(w)
    x=g.standard_t(7 if audit else 19,size=(STEPS,N,D));t=g.normal(size=(L,D))
    if audit:
        x=.82*x+.30*np.roll(x,1+q,axis=-1);t=.82*t+.30*np.roll(t,1+q,axis=-1)
    z=x@w+g.normal(0,.15,(STEPS,N));target=t@w+g.normal(0,.10,L)
    y=z.copy();folds=0
    for i in range(STEPS):
        a,b=g.lognormal(0,.84 if audit else .55),g.normal(0,1.3)
        v=y[i]
        if p==2 and g.random()<(.26+.09*q):
            v=np.abs(v+.21*(q-1))+.18*v;folds+=1
            if g.random()<.22:v=-v
        if q==0:v=np.exp(np.clip(.86*v,-6,6))
        elif q==1:v=np.arcsinh(v*1.4)
        else:v=v+.75*v**3
        if p==1 and g.random()<.8:v=np.round(np.clip(v,-1.25,1.25)*2)/2
        y[i]=a*v+b
    return q,(x,y,z,t,target,folds)
def zg(x):
    c=x-np.median(x)
    return np.clip(c/(.18+1.48*np.median(abs(c))),-2.7,2.7)
def prep(f):
    x,y,z,t,target,folds=f
    return x,np.stack([zg(v) for v in y]),np.stack([rank(v)*1.60 for v in y]),np.sign(y[:,I]-y[:,J]),x[:,I]-x[:,J],z,t,target,folds
def fit(f,k):
    x,Y,R,S,diff,z,t,target,folds=f
    w=np.zeros(D);picked=0;prev=np.zeros(D)
    for a,b,c,s,d,latent in zip(x,Y,R,S,diff,z):
        p=a@w;n=len(a)
        g=a.T@np.clip(p-b,-1.1,1.1)/n
        h=a.T@(p-c)/n
        u=-(d.T@(s/(1+np.exp(np.clip(s*(d@w),-14,14)))))/len(d)
        tie=float(np.mean(s==0))
        if k==0:d0=g
        elif k==1:d0=h
        elif k==2:d0=u
        elif k==3:d0=.54*h+.46*g
        elif k==4:d0=.68*h+.32*u
        elif k==5:d0=.66*u+.34*g
        elif k==6:
            sw=tie>.22;picked+=sw;d0=(.75*h+.25*u) if sw else (.52*h+.48*g)
        elif k==7:
            sw=g@h>=0;picked+=sw;d0=(.48*g+.52*h) if sw else h
        elif k==8:
            d0=.76*u+.24*prev;prev=d0.copy()
        elif k==9:d0=a.T@(p-latent)/n
        else:raise ValueError(k)
        w-=.17*np.clip(d0,-1.4,1.4)
    p=t@w
    a=np.sign((p[U]-p[V])*(target[U]-target[V]))
    acc=(np.mean(a)+1)/2
    mse=float(np.mean((p-target)**2)/(.10+np.mean(target**2)))
    return dict(acc=float(acc),mse=mse,objective=float(1-acc+.15*mse),tie=float(np.mean(S==0)),fold=folds,switch=int(picked))
def dev():
    scores=np.zeros((3,9))
    for s in range(1047,1050):
        for e in range(9):
            q,z=fixture(s,e,5,False);p=prep(z)
            for j in range(9):scores[q,j]+=fit(p,j)['objective']
    return np.argmin(scores,axis=1).tolist()
def run(s,F):
    credit=np.zeros((3,9));count=np.zeros_like(credit)+2;out=[]
    for e in range(E):
        q,z=fixture(s,e,6,True);q1,t=fixture(s,e,7,True);assert q==q1
        va,te=prep(z),prep(t); p=F[q]; cand=np.array([j for j in range(9)if j!=p]);row={}
        for arm in AA:
            if arm in AA[:3]:
                a=r(s,e,80).gumbel(size=len(cand))
                if arm=='carry':a+=8*(credit[q,cand]/count[q,cand]+.11/np.sqrt(count[q,cand]))
                dest=np.argsort(-a)[:4] if arm!='cyclic' else (np.arange(4)+e)%len(cand)
                c=[p,*cand[dest].tolist()]
                v=[fit(va,j)['objective']for j in c];j=int(np.argmin(v))
                k=c[j]if v[j]<.996*v[0] else p
                if arm=='carry':
                    for ix,y in zip(c[1:],v[1:]):
                        credit[q,ix]+=np.clip((v[0]-y)/(.03+v[0]),-.7,.7);count[q,ix]+=1
            else:k={'fixed':p,'scale':0,'rank':1,'ordinal':2,'oracle':9}[arm];c=[];v=[]
            row[arm]=dict(chosen=k,cand=c,val=v,result=fit(te,k))
        out.append(row)
    return dict(seed=s,arms=AA,fixed=F,out=out)
def verify(root):
    q=np.array([-1.,-1.,.3,1.7,2.])
    assert np.array_equal(rank(q),rank(9.+3*np.exp(q)))
    assert rank(q)[0]==rank(q)[1]
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            b=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
if __name__=='__main__':
    verify(Path(sys.argv[1]));p=dev()
    for s in map(int,sys.argv[3:]):
        assert 1051<=s<=1056
        with (Path(sys.argv[2])/f'{s}.json').open('x') as f:json.dump(run(s,p),f,sort_keys=True,separators=(',',':'))
