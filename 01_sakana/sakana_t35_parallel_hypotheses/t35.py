import numpy as np,sys,json,hashlib,subprocess
from pathlib import Path
D=7;T=48;N=14;Q=24
# decision mode, evidence source, persistence
RULE=[(0,0,0),(1,0,1),(1,1,2),(1,2,1),(2,0,1),(2,1,2),(2,2,1),(3,1,2),(3,2,1)]
A=('carry','wipe','cyclic','fixed','average','single','oracle')
def r(s,*t):return np.random.default_rng(np.random.SeedSequence([s,*t]))
def fixture(seed,e,tag,audit):
    ctx=int(r(seed,e,51).integers(3));g=r(seed,e,tag);p=e//8 if audit else 0
    w=g.normal(0,.52,D);v=w.copy();ii=g.choice(D,4,replace=False)
    v[ii]=-.58*w[ii]+.22*g.normal(size=4)
    t=int(g.integers(15,21));close=t+(6 if p==0 else 8 if p==1 else 11)
    perm=g.random()<(.34+.16*ctx)
    weights=np.tile(w,(T,1));weights[t:(T if perm else close)]=v
    # Nonpersistent worlds generate the same observations initially but keep their clean target fixed.
    clean=weights.copy()
    if not perm:clean[t:close]=w
    x=g.normal(size=(T,N,D));xt=g.normal(size=(T,19,D))
    if audit:
        x=.8*x+.38*np.roll(x,1+ctx,axis=-1);xt=.8*xt+.38*np.roll(xt,1+ctx,axis=-1)
        x*=g.uniform(.78,1.26,D);xt*=g.uniform(.78,1.26,D)
    y=(x*weights[:,None,:]).sum(-1)+g.normal(0,.19,(T,N))
    z=g.random(y.shape)<(.075+.045*p)
    y[z]+=g.choice([-1,1],int(z.sum()))*g.uniform(1.1,4.1,int(z.sum()))
    yt=(xt*clean[:,None,:]).sum(-1)+g.normal(0,.16,(T,19))
    return ctx,(x,y,xt,yt,t,close,perm)
def updater(x,e,lr,clip):
    return lr*(x.T@np.clip(e,-clip,clip)/len(x))
def execute(z,which):
    x,y,xt,yt,start,close,perm=z
    w=np.zeros((2,D));score=0.;fr=0;resets=0;win=0;evi=0;loss=[];q=0.; calls=0
    if which in range(len(RULE)):m,et,k=RULE[which]
    for i in range(T):
        if which==-1: # strong single learner: same data, two sequential gradient calls
            prediction=xt[i]@w[0]
            for _ in range(2):
                er=x[i]@w[0]-y[i];w[0]-=updater(x[i],er,.106,.95);calls+=1
        else:
            if which==-2: # diagnostic lower loss branch for current clean probe only
                pred=xt[i]@w.T
                prediction=pred[:,int(np.argmin(((pred-yt[i,:,None])**2).mean(0)))]
            else:
                if m==0:q=.5
                elif m in (1,3):q=1/(1+np.exp(-np.clip(score*6,-8,8)))
                else:q=(1. if win>0 else 0.) if fr>=k else .5
                prediction=(xt[i]@w.T)@np.array([1-q,q])
                evi+=int(q==0 or q==1)
            er=x[i]@w.T-y[i,:,None]
            w[0]-=updater(x[i],er[:,0],.063,.82)
            w[1]-=updater(x[i],er[:,1],.245,2.15)
            calls+=2
            if which>=0 and m:
                a,b=er.T
                if et==0:delta=float(np.mean(np.minimum(a*a,2.5)-np.minimum(b*b,2.5)))
                if et==1:delta=float(np.mean(np.minimum(abs(a),1.1)-np.minimum(abs(b),1.1)))
                if et==2:delta=.42*float(np.mean(np.sign(abs(a)-abs(b))))
                score=.65*score+.35*delta
                prev=win;win=int(np.sign(score)) if abs(score)>.075 else 0
                fr=(fr+1 if win==prev else 1) if win else 0
                if m==3 and fr>=k+2 and i>=9 and (i%3==0):
                    if win>0:w[0]=.72*w[1]+.28*w[0]
                    else:w[1]=.72*w[0]+.28*w[1]
                    resets+=1;fr=0
        loss.append(float(np.mean((prediction-yt[i])**2)))
    den=.15+float(np.mean(yt*yt))
    assert calls==T*2
    return dict(loss=float(np.mean(loss[10:])/den),change=float(np.mean(loss[start:close])/den),
                post=float(np.mean(loss[close:close+7])/den),grads=calls,hard=evi,reseeds=resets,permanent=perm)
def develop():
    x=np.zeros((3,len(RULE)))
    for s in range(1037,1040):
        for e in range(10):
            cat,f=fixture(s,e,5,False)
            for j in range(len(RULE)):x[cat,j]+=execute(f,j)['loss']
    return np.argmin(x,axis=1).tolist()
def run(s,p):
    prior=np.zeros((3,len(RULE)));count=np.zeros_like(prior)+2
    out=[]
    for e in range(Q):
        cat,val=fixture(s,e,6,True);cate,test=fixture(s,e,7,True);assert cat==cate
        row={};base=p[cat];cand=np.array([j for j in range(len(RULE))if j!=base])
        for arm in A:
            if arm in ('carry','wipe','cyclic'):
                z=r(s,e,75).gumbel(size=len(cand))
                if arm=='carry':z+=8*(prior[cat,cand]/count[cat,cand]+.13/np.sqrt(count[cat,cand]))
                cs=[base,*[int(cand[j]) for j in np.argsort(-z)[:4]]]
                if arm=='cyclic':cs=[base,*[int(cand[(e+i)%len(cand)])for i in range(4)]]
                v=[execute(val,j)for j in cs];ls=[t['loss']for t in v]
                k=int(np.argmin(ls));chosen=cs[k] if ls[k]<ls[0]*.995 else base
                if arm=='carry':
                    for j,l in zip(cs[1:],ls[1:]):
                        prior[cat,j]+=float(np.clip((ls[0]-l)/(.07+ls[0]),-.7,.7));count[cat,j]+=1
            else:cs=[];v=[];chosen={'fixed':base,'average':0,'single':-1,'oracle':-2}[arm]
            row[arm]=dict(chosen=chosen,choices=cs,val=v,audit=execute(test,chosen))
        out.append(row)
    return dict(seed=s,names=A,frozen=p,out=out)
def verify(root):
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            b=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
if __name__=='__main__':
    verify(Path(sys.argv[1]));p=develop()
    for s in map(int,sys.argv[3:]):
        assert 1041<=s<=1046
        with (Path(sys.argv[2])/f'{s}.json').open('x') as f:json.dump(run(s,p),f,sort_keys=True,separators=(',',':'))
