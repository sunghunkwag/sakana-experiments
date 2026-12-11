import json,sys,hashlib,subprocess
from pathlib import Path
import numpy as np
K=6; E=30; STEPS=12; N=24; H=.025; LR=.63
ARMS=('carry','wipe','fixed','uniform','shuffled','dense','analytic')
def rng(seed,*tag):return np.random.default_rng(np.random.SeedSequence([seed,*tag]))
def fw(x,w,a,read,grad=False):
    h=np.zeros(len(x)); out=h.copy()
    if grad: D=np.zeros_like(x); G=D.copy()
    for i in range(K):
        p=np.tanh(a[i]*h+x[:,i]*w[i])
        if grad:
            S=.61*(1-p*p)
            D=D*(.39+S*a[i])[:,None]
            D[:,i]+=S*x[:,i]; G+=read[i]*D
        h=.39*h+.61*p; out+=read[i]*h
    return (out,G) if grad else out
def task(seed,e,audit):
    g=rng(seed,e,9); q=int(g.integers(3)); phase=(e//10)%3 if audit else (e//3)%3
    a=g.uniform(.11,1.25,K)
    if audit and phase!=0: a[g.integers(0,K,2)]*=-1
    b=np.zeros(K)
    if not audit: pivots=[(0,2),(2,4),(4,5)][q]
    else: pivots=([(0,2),(2,4),(4,5)] if phase==0 else [(1,3),(3,5),(0,4)] if phase==1 else [(1,4),(0,2),(2,5)])[q]
    b[list(pivots)]=g.uniform(.6,1.6,2)*g.choice([-1,1],2)
    b+=g.normal(0,.11,K)
    read=g.dirichlet(np.ones(K)*1.2)*.46
    read[list(pivots)]+=.27
    v=g.uniform(.6,1.35,K)
    def data(tag,n):
        r=rng(seed,e,tag)
        x=r.normal(size=(n,K))*v
        if audit: x=x*.85+.32*np.roll(x,1+phase,axis=1)
        if audit and phase==2:
            x*=np.where(r.random((n,1))<.15,1.8,.85)
        y=fw(x,b,a,read)+r.normal(0,.022,n)
        return x,y
    return q,a,read,data(30,STEPS*N),data(40,120)
def simulation(z,seed,e,arm,pri=None,num=None,pair=None):
    q,a,read,train,test=z; w=np.zeros(K)
    usage=np.zeros(K,dtype=int); eff=np.zeros(K)
    for s in range(STEPS):
        x,y=[v[s*N:(s+1)*N] for v in train]
        r=rng(seed,e,s,80)
        norm=.025+float(np.mean(y*y))
        def loss(w):return np.mean((fw(x,w,a,read)-y)**2)/norm
        def slope(d):return (loss(w+H*d)-loss(w-H*d))/(2*H)
        score=np.zeros(K)
        if arm=='analytic':
            yp,d=fw(x,w,a,read,True)
            score=2*(yp-y)@d/(len(y)*norm)
        elif arm=='dense':
            for k in range(2):
                d=r.choice([-1.,1.],K)
                score+=slope(d)*d/2
        else:
            if arm in ('carry','wipe'):
                ranks=pri[q]/num[q]+.12/np.sqrt(num[q])
                first=int(np.argmax(ranks+1.e-7*r.random(K)))
                second=int(r.choice([i for i in range(K) if i!=first]))
                indices=[first,second]
            elif arm=='fixed':indices=pair
            else:indices=r.choice(K,2,replace=False)
            values=[]
            for i in indices:
                d=np.zeros(K);d[i]=1.;values.append(float(slope(d)));usage[i]+=1
            alloc=indices if arm!='shuffled' else rng(seed,e,s,81).permutation(K)[indices]
            score[alloc]=values
            if arm in ('carry','wipe'):
                for i,v in zip(indices,values):pri[q,i]+=min(abs(v),3.);num[q,i]+=1
        eff+=abs(score)
        w=np.clip(w-np.clip(LR*score,-.27,.27),-2.7,2.7)
    x,y=test; val=float(np.mean((fw(x,w,a,read)-y)**2)/(.025+np.mean(y*y)))
    return dict(loss=val,usage=usage.tolist(),effect=eff.tolist())
def dev():
    import itertools
    pairs=list(itertools.combinations(range(K),2))
    losses=np.zeros((3,len(pairs)))
    for seed in range(997,1000):
        for e in range(9):
            z=task(seed,e,False)
            for j,p in enumerate(pairs): losses[z[0],j]+=simulation(z,seed,e,'fixed',pair=list(p))['loss']
    return [list(pairs[j]) for j in np.argmin(losses,axis=1)]
def audit(seed,fixed):
    pri=np.zeros((3,K)); num=np.ones((3,K))*2; out=[]
    for e in range(E):
        z=task(seed,e,True); a={}
        for mode in ARMS:
            s,c=(pri,num) if mode=='carry' else (np.zeros((3,K)),np.ones((3,K))*2)
            a[mode]=simulation(z,seed,e,mode,s,c,fixed[z[0]])
        out.append({'q':z[0],'res':a})
    return dict(seed=seed,graph=(pri/num).tolist(),names=ARMS,fixed=fixed,tasks=out)
def verify(p):
    z=task(990,0,False);q,a,read,(x,y),_=z
    x=x[:N];w=rng(990,888).normal(0,.4,K)
    _,g=fw(x,w,a,read,True)
    for i in range(K):
        dx=np.eye(K)[i]*1.e-5
        assert np.allclose((fw(x,w+dx,a,read)-fw(x,w-dx,a,read))/(2.e-5),g[:,i],atol=1.e-8)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        root=p/k
        assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            b=(root/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
if __name__=='__main__':
    verify(Path(sys.argv[1]));p=dev()
    for s in map(int,sys.argv[3:]):
        assert 1001<=s<=1006
        with (Path(sys.argv[2])/f'{s}.json').open('x') as f:json.dump(audit(s,p),f,sort_keys=True,separators=(',',':'))
