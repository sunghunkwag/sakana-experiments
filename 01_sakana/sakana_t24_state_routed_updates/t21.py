import numpy as np,sys,hashlib,json,itertools,subprocess,os
from pathlib import Path
MODES=('carry','frozen','wipe','fixed','weights')
BASE=(0,0,0,5,0)
D=10;T=12;STEPS=24
def rng(seed,*p):return np.random.default_rng(np.random.SeedSequence([seed,*p]))
def fixture(seed,epoch,stage):
    r=rng(seed,epoch,stage)
    kind=(np.arange(T)//4)[:,None,None]
    sign=r.uniform(.5,1.8,(T,1,D))
    n=STEPS*16+128
    x=r.normal(size=(T,n,D))
    if stage in (1,9):
        base=x.copy();s=np.geomspace(.18,2.1,D)
        x=np.where(kind==0,(.42*base+.84*np.roll(base,1,axis=-1))*s,base)
        x=np.where(kind==1,(.44*base+.9*r.normal(size=(T,n,1)))*sign,x)
        x=np.where(kind==2,base*sign*(r.random((T,n,D))<.36)+.09*(r.exponential(size=(T,n,D))-1),x)
    else:
        x*=np.where(kind==0,np.geomspace(.27,2.2,D),sign)
        x=np.where(kind==1,x*(r.random((T,n,D))<.35),x)
    teacher=r.normal(size=(T,D,1))*.66
    y=x@teacher+r.normal(size=(T,n,1))*(.14+.12*(kind==2))
    return x,y
def pair(x,y,kind):
    if kind==0:return (x+y)*.5
    if kind==1:return np.clip(x-y,-2,2)
    if kind==2:return np.where(abs(x)>abs(y),x,y)
    return np.where(x*y>=0,(x+y)*.5,0)
def train(b,f,initial=None,scale=1.):
    x,y=f
    w=np.zeros((T,D,1)) if initial is None else initial.copy()
    m=np.zeros_like(w);s=np.zeros_like(w);u=np.zeros_like(w);z=np.zeros_like(w)
    for k in range(STEPS):
        xx=x[:,k*16:k*16+16];yy=y[:,k*16:k*16+16]
        g=xx.transpose(0,2,1)@(xx@w-yy)/16
        m=.78*m+.22*g;s=.89*s+.11*g*g
        tt=[g,m,g/(.25+s**.5),u,w,z]
        u=np.clip(pair(pair(tt[b[2]],tt[b[3]],b[0]),tt[b[4]],b[1]),-2,2)
        w=w-.12*scale*u
    def loss(lo,hi):
        yy=y[:,lo:hi]; return float(np.mean(np.mean(((x[:,lo:hi]@w)-yy)**2,axis=1)/(np.mean(yy**2,axis=1)+.05)))
    return loss(-128,-64),loss(-64,None),w
def propose(p,s,n,seed,ep,stream):
    variants=[]
    r=rng(seed,ep,stream)
    q=(s/n+.16/np.sqrt(n))
    prob=np.exp(5*(q-q.max()));prob/=prob.sum()
    for k in range(4):
        typ=int(r.choice(4,p=prob)); b=list(p)
        if typ==0:b[r.integers(2,5)]=int(r.integers(6))
        if typ==1:b[r.integers(0,2)]=int(r.integers(4))
        if typ==2:
            i,j=r.choice([2,3,4],2,replace=False);b[i],b[j]=b[j],b[i]
        if typ==3:b[0],b[2],b[3]=[int(r.integers(u)) for u in (4,6,6)]
        variants.append((tuple(b),typ))
    return variants
def choose(parent,variants,f,init=None):
    candidates=[parent,*[x[0] for x in variants]]
    results=[train(candidate,f,init) for candidate in candidates]
    p=results[0][0]
    i=min(range(len(results)),key=lambda j:results[j][0])
    if results[i][0]>.995*p:i=0
    return candidates,results,i
def run(seed):
    state={m:[BASE,np.zeros(4),np.ones(4)*2,None] for m in MODES}
    devcal=fixture(seed,99,0)
    # Stronger fixed control: 5 paid development optimizer configurations (reported separately).
    fixed_pool=[(BASE,.65),(BASE,1.3),((2,2,2,5,2),.4),((2,2,2,5,2),.8),((2,2,1,5,1),1.5)]
    fixed=min(fixed_pool,key=lambda p:train(p[0],devcal,scale=p[1])[0])
    trace=[]
    for ep in range(12):
        f=fixture(seed,ep,0); row={}
        for mode in MODES:
            b,s,n,w=state[mode]
            var=[] if mode=='fixed' else propose(b,s,n,seed,ep,2)
            cand,R,i=choose(b,var,f,w if mode=='weights' else None) if var else ([fixed[0]],[],0)
            if mode=='fixed':
                # Fixed control does not search: billed compute is reported separately.
                rr=train(fixed[0],f,scale=fixed[1]);chosen=fixed[0];i=0
            else:rr=R[i];chosen=cand[i]
            if mode in ('carry','frozen'):state[mode][0]=chosen
            if mode=='weights':state[mode][3]=rr[2]
            if mode=='carry':
                for j,(_,typ) in enumerate(var,1):
                    gain=np.clip((R[0][0]-R[j][0])/max(R[0][0],1e-10),-.5,.5)
                    s[typ]+=gain;n[typ]+=1
            row[mode]=dict(selected=i,rule=chosen,edits=[x[1] for x in var],candidates=cand,
                loss=rr[:2],trial_losses=[x[0] for x in R],duplicate=len(var)-len(set(cand)-{b}) if var else 0,
                rejected=len(var)-int(i!=0),credit=s.tolist(),count=n.tolist(),fits=1 if mode=='fixed' else 5)
        trace.append(row)
    f=fixture(seed,100,9)
    final={m:train(fixed[0] if m=='fixed' else state[m][0],f,state[m][3] if m=='weights' else None,scale=fixed[1] if m=='fixed' else 1.)[1] for m in MODES}
    probe={}
    for ep in (0,11):
        probe[ep]={}
        for mode in ('carry','frozen','wipe'):
            q=trace[ep][mode]
            var=propose(BASE,np.array(q['credit']),np.array(q['count']),seed,101,17)
            cand,R,i=choose(BASE,var,f)
            probe[ep][mode]=dict(gain=100*(R[0][1]-R[i][1])/R[0][1],selected=cand[i],trials=[r[:2] for r in R])
    return dict(seed=seed,trace=trace,final=final,probe=probe,fixed=fixed)
if __name__=='__main__':
    roots=Path(sys.argv[2]);up=json.loads(Path('UPSTREAM.json').read_text())
    for k,v in up.items():
        d=roots/k;assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            data=(d/f).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()==h
    with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1])),f,separators=(',',':'))
