import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
M=('carry','wipe','random_editor','fixed','uniform','random_cases','sham')
def rng(*s):return np.random.default_rng(np.random.SeedSequence(s))
def fixture(s,i,split):
 g=rng(s,i,113+split);d=8
 W=g.normal(size=d)*.7
 rot=np.linalg.qr(g.normal(size=(d,d)))[0] if split else np.eye(d)
 perm=g.permutation(4)
 scales=np.full((4,d),.25)
 for j,k in enumerate(perm):scales[j,j*2:j*2+2]=[1.3,1.7+g.random()]
 c=(i//3)%2
 def batch(n,norm,eval=False):
    x=(g.normal(size=(*n,d)) if not split or eval else g.standard_t(5,size=(*n,d))*.78)
    x=(x*scales)@rot if x.ndim==3 else (x*scales[None,None,:,:])@rot
    y=x@W+g.normal(size=x.shape[:-1])*(.14 if eval else .23)
    if not eval:
        bad=perm[0]; level=.24+1.22*c
        if x.ndim==3:y[:,bad]+=g.normal(size=y[:,bad].shape)*level
        else:y[:,:,bad]+=g.normal(size=y[:,:,bad].shape)*level
        if split:
            if x.ndim==3:y[:,perm[1]]+=.36*np.tanh(x[:,perm[1],0])*g.normal(size=y[:,perm[1]].shape)
    return x,y
 # (steps, cases, groups, dim) for probes/common candidates; reshape banks to the needed step axis.
 A,Y=batch((32*8,4),None);B,Z=batch((32*4,4),None);E,F=batch((32*8,4),None)
 A=A.reshape(32,8,4,d);Y=Y.reshape(32,8,4)
 B=B.reshape(32,4,4,d);Z=Z.reshape(32,4,4)
 xx,yy=batch((4,192,4),None,True)
 # Validation and test are new, group-matched random draws, no use in fitting.
 v=(xx[0].transpose(1,0,2),yy[0].T)
 q=(xx[1].transpose(1,0,2),yy[1].T)
 return A,Y,B,Z,E.reshape(32,8,4,d),F.reshape(32,8,4),v,q,c
def train(f,s,i,k):
 A,Y,B,Z,E,F,v,q,_=f
 w=np.zeros(A.shape[-1]); n=np.zeros(4); counts=np.zeros(4,dtype=int)
 gen=rng(s,i,707)
 random_groups=gen.integers(4,size=32);perms=[gen.permutation(4) for _ in range(32)]
 for t in range(32):
    b=B[t];z=Z[t];r=b@w-z
    sq=r*r;g=(r[:,:,None]*b).mean(0)
    stat=[sq.mean(0),np.sort(sq,axis=0)[:3].mean(0),np.linalg.norm(g,axis=1)/(1+.35*n),sq.mean(0) if t<16 else np.sort(sq,axis=0)[:3].mean(0)]
    if k==0:js=np.arange(8)%4
    elif k==5:js=np.full(8,random_groups[t])
    elif k==6:js=np.full(8,int(np.argmax(stat[0][perms[t]])))
    else:js=np.full(8,int(np.argmax(stat[k-1]/(1+.035*n))))
    n*=.9;n+=np.bincount(js,minlength=4)
    counts+=np.bincount(js,minlength=4)
    base=(np.arange(8)+t)%4
    a=np.concatenate([A[t,np.arange(8),base],E[t,np.arange(8),js]])
    y=np.r_[Y[t,np.arange(8),base],F[t,np.arange(8),js]]
    grad=a.T@(a@w-y)/16
    w-=.10*np.clip(grad,-3,3)
 def score(v):
    x,y=v;m=np.mean((x@w-y)**2,axis=1)/(np.mean(y*y,axis=1)+.05)
    return [float(.7*m.mean()+.3*m.max()),*[float(z) for z in m]]
 return [score(v),score(q),counts.tolist()]
def table(s,st,n):
 out=[]
 for j in range(n):
    i=j+st*132; f=fixture(s,i,int(st==1))
    a=[train(f,s,i,k) for k in range(7)]
    out.append(dict(c=f[-1],table=a))
 return out
def run(s,p):
 d=table(s,0,24);e=table(s,2 if p else 1,24 if p else 42)
 dev={c:[r['table'] for r in d if r['c']==c] for c in (0,1)}
 fixed={c:min(range(7),key=lambda k:sum(a[k][0][0] for a in v)) for c,v in dev.items()}
 base=np.array([[np.mean([100*(a[0][0][0]-a[j][0][0])/a[0][0][0] for a in dev[c]]) for j in range(1,5)] for c in (0,1)])
 sums=base*2;N=np.full((2,4),2.)
 out=[]
 for i,r in enumerate(e):
    c=r['c'];a=r['table'];loc={}
    search={'carry':(np.argsort(-(sums[c]/N[c]+8/np.sqrt(N[c])),kind='stable')[:2]+1).tolist(),
            'wipe':(np.argsort(-base[c],kind='stable')[:2]+1).tolist(),
            'random_editor':(rng(s,i,209).choice(4,2,replace=False)+1).tolist()}
    rv=lambda j,k:100*(a[0][k][0]-a[j][k][0])/a[0][k][0]
    for m in M:
        cand=search.get(m,[])
        if cand:
            b=max(cand,key=lambda j:rv(j,0));j=b if rv(b,0)>.5 else 0
        else:j=dict(fixed=fixed[c],uniform=0,random_cases=5,sham=6)[m]
        if m=='carry':
            for b in cand:sums[c,b-1]+=rv(b,0);N[c,b-1]+=1
        loc[m]=dict(chosen=j,options=cand,gain=rv(j,1),cost=a[j][1][0],groups=a[j][1][1:],fit=1+len(cand),failed=sum(rv(b,0)<=.5 for b in cand))
    out.append(dict(r,arms=loc,oracle=max(rv(j,1) for j in range(7))))
 return dict(seed=s,pilot=p,dev=d,trace=out)
if __name__=='__main__':
 root=Path(sys.argv[2]);p='--pilot' in sys.argv
 if not p:assert json.loads(Path('pilot_summary.json').read_text())['headroom']>=2
 for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
    d=root/k; assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
    for f,h in v['blobs'].items():
        x=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(x)).encode()+b'\x00'+x).hexdigest()==h
 with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
