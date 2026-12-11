import argparse,json,pathlib
import numpy as np
C=np.array([[0,0],[1,0],[0,1],[1,1],[.5,0],[0,.5],[.5,.5]])
L=np.array([[0,0],[1,1],[.75,.75],[.5,.5],[.375,.375],[.25,.25],[.125,.125]])
X=np.array([[0,0],[1,0],[.6667,0],[.3333,0],[0,1],[0,.6667],[0,.3333]])
G=np.stack(np.meshgrid(np.linspace(0,1,21),np.linspace(0,1,21)),axis=-1).reshape(-1,2)
N=['addfit','circuit','damped','guard','endpoint','single','diag','axis','commit','none','sham','oracle','carry','wipe']
FIXED=list(range(10))
P=6
def features(p):
    a,b=p.T
    return np.array([a,b,a*a,b*b,a*b]).T
D=features(C);F=features(G)
A=np.linalg.pinv(D[1:,:4]);reg=np.linalg.pinv(D[1:,:])
def measure(f,n,phase,dev):
    sig=[.015,.022,.037,.06 if dev else .082][phase]
    eps=n.normal(size=7)*sig
    common=n.normal(0,sig)
    bias=n.normal(size=2)*(.0 if phase<2 else sig*.5)
    return lambda p:f(p)+eps+common+p@bias
def solve(obs,k):
    v=obs[1:]-obs[0]
    sep=A@v
    both=reg@v
    cross=obs[3]-obs[1]-obs[2]+obs[0]
    if k==0: w=np.r_[sep,0.]
    elif k==1: w=np.r_[both[:4],cross]
    elif k==2: w=np.r_[.5*(sep+both[:4]),.5*cross]
    elif k==3:
        w=np.r_[both[:4],cross]
        # do not extrapolate past strong predicted deterioration near an observed corner
        if abs((obs[6]-obs[0])-(features(C[6:7])@w)[0])>.06:
            return C[int(np.argmin(obs))]
    else:w=np.r_[both[:4],-cross]
    pp=F@w
    if k==3: pp=pp+.045*(G[:,0]*G[:,1])
    return G[int(np.argmin(pp))]
def fixture():
    coeff=np.array([-.5,-.5,.2,.3,.8])
    y=1+features(C)@coeff
    assert abs(y[3]-y[1]-y[2]+y[0]-.8)<1e-12
    assert np.allclose(reg@(y[1:]-y[0]),coeff)
    assert min(1+y[1]-y[0],1+y[2]-y[0])<1<y[3]
def task(r,n,phase,dev):
    flag=int(r.integers(2))
    a,b=-r.uniform(.23,.82,2)
    c,d=r.uniform(.11,.54,2)
    e=[0.,(1.+.2*flag)*r.uniform(.60,1.12),r.choice([-1,1],p=[.62,.38])*r.uniform(.50,1.04),r.uniform(-.85,.9)][phase]
    if phase==2 and e<0 and r.random()<.4:a,b=r.uniform(.03,.3,2)
    uv=r.uniform(.28,.82,2);amp=r.uniform(-.33,.65);amp2=r.choice([-1,1])*r.uniform(.18,.58)
    def f(p):
        s,t=p.T
        z=1+a*s+b*t+c*s*s+d*t*t+e*s*t
        if phase==3:
            z=z+amp*np.maximum(s+t-uv[0]-uv[1],0)+amp2*np.tanh(12*(s-uv[0]))*np.tanh(12*(t-uv[1]))*s*t
        return z
    obs=measure(f,n,phase,dev)
    o=obs(C)
    # Match the scalar-query budget using independent geometry casts of the same seven noise slots.
    acts=np.array([solve(o,k) for k in range(4)]+[C[o.argmin()],C[:3][o[:3].argmin()]])
    other=[L[np.argmin(obs(L))],X[np.argmin(obs(X))],C[3],C[0],solve(o,4),G[np.argmin(f(G))]]
    # Single/commit/none have the same acquired panel but discard unused entries.
    steps=np.concatenate([acts,other]); out=f(steps)
    return flag,acts,out,f
def score(t,w):
    return float(t[3]((w@t[1])[None,:])[0])
def experiment(seed,dev):
    r=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    prev=np.zeros((2,P)); eye=np.eye(P); rows=[]
    for j in range(24):
        ph=j//6
        sup=[task(*r[:2],ph,dev) for _ in range(4)]
        aud=[task(*r[2:],ph,dev) for _ in range(8)]
        sc=np.array([t[2][:P] for t in sup]); m=sc.mean(0)
        w={}
        for key,h in [('carry',np.mean([prev[t[0]] for t in sup],axis=0)),('wipe',np.zeros(P))]:
            i,k=np.argsort(m+.5*h,kind='stable')[:2]
            a=np.array([0.,.25,.5,.75,1.])
            cand=a[:,None]*eye[i]+(1.-a[:,None])*eye[k]
            v=np.array([np.mean([score(t,u) for t in sup]) for u in cand])+.5*(cand@h)
            w[key]=cand[np.argmin(v)]
        for f in range(2):
            p=sc[[t[0]==f for t in sup]]
            if p.size:
                p=p.mean(0);prev[f]=.77*prev[f]+.23*(p-p.mean())
        rows.append(dict(j=j,phase=ph,form={k:v.tolist() for k,v in w.items()},
                         audit=[t[2].tolist()+[score(t,u) for u in w.values()] for t in aud]))
    return dict(seed=seed,rows=rows)
def rows(xs):return [r for x in xs for r in x['rows']]
def mat(rs):return np.array([y for r in rs for y in r['audit']])
def regret(x):return x-x[:,11:12]
def means(x):return dict(zip(N,x.mean(0)))
def rel(x,y):return 100*(1-x/max(y,1e-12))
def dump(path,o):path.write_text(json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n')
def audit(xs,best):
    rs=rows(xs)
    phases=[mat([r for r in rs if r['phase']==i]) for i in range(4)]
    q=regret(phases[1]).mean(0); late=np.concatenate(phases[2:]); m=regret(late).mean(0); b=N.index(best)
    w=[]
    for d in xs:
        e=regret(mat(d['rows'][:12])).mean(0);z=regret(mat(d['rows'][12:])).mean(0)
        w.append([rel(e[-2],e[-1]),rel(z[-2],z[-1]),rel(z[-2],z[b])])
    ar=np.array(w)
    growth=float(np.mean(ar[:,1]-ar[:,0]))
    joint=int(((ar[:,1]>0)&(ar[:,2]>0)).sum())
    ci=np.percentile(ar[np.random.default_rng(45).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    bad=(phases[1]>1+1e-10).mean(0)
    return dict(best=best,phase_loss=[means(x) for x in phases],phase_regret=[means(regret(x)) for x in phases],phase_worse=[means(x>1+1e-10) for x in phases],
       late=means(late),late_regret=means(regret(late)),narrow_gain=rel(q[1],q[0]),pass_narrow=bool(rel(q[1],q[0])>=15 and bad[1]-bad[0]<=.05),
       late_wipe=rel(m[-2],m[-1]),late_fixed=rel(m[-2],m[b]),ci=ci.tolist(),growth=growth,joint=joint,per_seed=w,
       pass_meta=bool(rel(m[-2],m[-1])>=5 and rel(m[-2],m[b])>=5 and ci[0]>0 and growth>=2 and joint>=5),
       edit_changes=sum(r['form']['carry']!=r['form']['wipe'] for r in rs))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args(); fixture()
    d=pathlib.Path(a.dir);d.mkdir(exist_ok=True)
    dev=a.mode=='dev';seeds=range(1137,1140) if dev else range(1141,1147) if a.mode=='audit' else [1141]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['gate_open'], 'Audit locked'
    xs=[experiment(s,dev) for s in seeds]
    for x in xs:dump(d/f"{x['seed']}.json",x)
    if dev:
        x=mat(rows(xs));m=x.mean(0);b=min(FIXED,key=lambda i:m[i])
        h=rel(x[:,FIXED+[12,13]].min(1).mean(),m[b])
        o=dict(best=N[b],headroom=h,gate_open=bool(h>=5),means=means(x));dump(d/'dev.json',o);print(o)
    if a.mode=='audit':
        o=audit(xs,cfg['best']);dump(d/'audit.json',o);print(json.dumps(o))
if __name__=='__main__':main()
