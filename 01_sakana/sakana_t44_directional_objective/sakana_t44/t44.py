import argparse,itertools,json,pathlib
import numpy as np
D=8
I=np.eye(D)
H=.52
PAIR=[(0,1),(2,3),(4,5),(6,7)]
COUP=np.array([(I[i]+I[j])/np.sqrt(2) for i,j in PAIR])
DIR=np.concatenate([I,COUP])
NAMES=['odd','diag','paired','half','even_pool','coupled_pool','axis_repeat','ortho_repeat','spsa','no_update','oracle','carry','wipe']
FIXED=list(range(9))

def step(x):
    return x*min(1.,1.65/max(1e-12,np.linalg.norm(x)))

def solve(A,g,rnd=False):
    w,V=np.linalg.eigh(A)
    return step(-V@((V.T@g)/np.clip(w,1.05,9.0)))

def smooth_f(x,target,A,phase,w,v):
    e=x-target
    sq=np.einsum('...i,ij,...j->...',e,A,e)*.5
    if phase==3:
        sq+=.75*(e@w)**4+.85*np.maximum(0,e@v+.22)**2
    return sq

def measure(f,u,eta):
    c,p,m=eta
    fp=f(H*u)+p
    fm=f(-H*u)+m
    ct=f(np.zeros(D))+c
    return (fp-fm)/(2*H),(fp+fm-2*ct)/H**2

def decode(odd,even):
    g=np.linalg.lstsq(DIR,odd,rcond=None)[0]
    v=np.clip(even[:D],.8,8.5)
    a=np.diag(.60*v+.40*3.2)
    tot=a.copy(); half=a.copy(); pool=np.eye(D)*np.median(np.diag(a))
    cp=pool.copy()
    for k,(i,j) in enumerate(PAIR):
        z=np.clip(even[D+k]-.5*(even[i]+even[j]),-3.,3.)
        tot[i,j]=tot[j,i]=z
        half[i,j]=half[j,i]=.50*z
        cp[i,j]=cp[j,i]=.58*z
    return np.stack([step(-g/4.7),solve(a,g),solve(tot,g),solve(half,g),solve(pool,g),solve(cp,g)])

def task(r,n,design,phase,dev):
    flag=int(r.integers(2)); target=r.normal(0,.51,D)
    diag=r.uniform(1.6,5.7,D)
    A=np.diag(diag)
    if phase:
        if phase==1: pairs=PAIR
        elif phase==2: pairs=[(1,2),(3,4),(5,6),(7,0)] if r.random()<.72 else PAIR
        else:
            p=r.permutation(D);pairs=list(zip(p[::2],p[1::2]))
        for i,j in pairs:
            A[i,j]=A[j,i]=.73*r.choice([-1,1])*np.sqrt(diag[i]*diag[j])
    w,v=np.linalg.qr(r.normal(size=(D,D)))[0][:,:2].T
    f=lambda p:smooth_f(p,target,A,phase,w,v)
    sc=[.035,.049,.086,.11 if dev else .155][phase]*(1+.55*flag)
    corr=[.88,-.65,.80,-.60][phase]
    z0,z1=n.normal(size=(2,12))
    c=float(n.normal(0,sc*.55))
    up=z0*sc
    um=(corr*z0+np.sqrt(1-corr*corr)*z1)*sc
    if phase>=2:
        k=n.integers(12)
        um[k]+=float(n.standard_t(4)*sc*.9)
    eta=(c,up,um)
    odd,even=measure(f,DIR,eta)
    ds=decode(odd,even)
    q=np.linalg.qr(design.normal(size=(D,D)))[0].T
    rs=design.choice([-1.,1.],size=(12,D))/np.sqrt(D)
    grads=[]
    for u in [np.concatenate([I,I[:4]]),np.concatenate([q,q[:4]]),rs]:
        y,_=measure(f,u,eta)
        g=np.linalg.solve(u.T@u+.18*I,u.T@y)
        grads.append(step(-g/4.7))
    all_d=np.concatenate([ds,np.array(grads),np.zeros((1,D)),target[None,:]])
    return flag,ds,np.array(f(all_d)/max(f(np.zeros(D)),1e-12)),f

def fixture():
    A=np.diag(np.arange(1,D+1,dtype=float));A[0,1]=A[1,0]=.45
    g=np.arange(D,dtype=float)/5
    f=lambda z:z@g+.5*np.einsum('...i,ij,...j->...',z,A,z)
    o,e=measure(f,DIR,(0,np.zeros(12),np.zeros(12)))
    assert np.allclose(o,DIR@g)
    assert np.allclose(e,np.einsum('ki,ij,kj->k',DIR,A,DIR))
    assert abs(e[8]-.5*(e[0]+e[1])-.45)<1e-10

def fit(ts,w):return float(np.mean([cost(t,w) for t in ts]))
def cost(t,w):
    p=w@t[1];f=t[3]
    return float(f(p)/max(f(np.zeros(D)),1e-12))

def experiment(seed,dev):
    rngs=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    prev=np.zeros((2,6)); rows=[]; B=np.eye(6)
    for gen in range(24):
        phase=gen//6
        sup=[task(*rngs[:3],phase,dev) for _ in range(4)]
        aud=[task(*rngs[3:],phase,dev) for _ in range(8)]
        sc=np.stack([t[2][:6] for t in sup]);m=sc.mean(0)
        opts={}
        for arm,pri in [('carry',np.mean([prev[t[0]] for t in sup],axis=0)),('wipe',np.zeros(6))]:
            i,k=np.argsort(m+.45*pri,kind='stable')[:2]
            alpha=np.array([1,0,.25,.50,.75])
            w=alpha[:,None]*B[i]+(1-alpha[:,None])*B[k]
            c=[fit(sup,z) for z in w]+.45*(w@pri)
            opts[arm]=w[int(np.argmin(c))]
        for f in range(2):
            val=sc[np.array([t[0]==f for t in sup])]
            if val.size:
                u=val.mean(0)
                prev[f]=.74*prev[f]+.26*(u-u.mean())
        rows.append(dict(gen=gen,phase=phase,expressions={k:w.tolist() for k,w in opts.items()},
                         scores=[t[2].tolist()+[cost(t,w) for w in opts.values()] for t in aud]))
    return dict(seed=seed,rows=rows)
def rows(xs):return [r for x in xs for r in x['rows']]
def mat(rs):return np.array([y for r in rs for y in r['scores']])
def mean(a):return dict(zip(NAMES,a.mean(0)))
def rel(a,b):return 100*(1-a/b)
def dump(path,o):path.write_text(json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n')
def summarize(xs,best):
    rs=rows(xs); phases=[mat([r for r in rs if r['phase']==i]) for i in range(4)]
    late=np.concatenate(phases[2:]); l=late.mean(0); b=NAMES.index(best)
    x=[]
    for v in xs:
        es=mat(v['rows'][:12]).mean(0);ls=mat(v['rows'][12:]).mean(0)
        x.append([rel(es[-2],es[-1]),rel(ls[-2],ls[-1]),rel(ls[-2],ls[b])])
    a=np.array(x); g=float((a[:,1]-a[:,0]).mean())
    ci=np.percentile(a[np.random.default_rng(44).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    w=int(((a[:,1]>0)&(a[:,2]>0)).sum()); p=phases[1];pm=p.mean(0)
    return dict(best=best,phases=[mean(x) for x in phases],late=mean(late),worsened=[mean(x>1+1e-10) for x in phases],
                narrow_pct=rel(pm[2],pm[1]),narrow=bool(rel(pm[2],pm[1])>=3 and np.mean(p[:,2]>1)-np.mean(p[:,1]>1)<=.05),
                late_vs_wipe=rel(l[-2],l[-1]),late_vs_fixed=rel(l[-2],l[b]),ci=ci.tolist(),growth=g,joint=w,contrasts=x,
                gates_meta=bool(rel(l[-2],l[-1])>=3 and rel(l[-2],l[b])>=3 and w>=5 and ci[0]>0 and g>=2),
                expressions_changed=sum(r['expressions']['carry']!=r['expressions']['wipe'] for r in rs))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args()
    d=pathlib.Path(a.dir);d.mkdir(exist_ok=True);fixture()
    dev=a.mode=='dev'; seeds=range(1127,1130) if dev else range(1131,1137) if a.mode=='audit' else [1131]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['gate_open'], 'Audit locked'
    xs=[experiment(s,dev) for s in seeds]
    for x in xs:dump(d/f"{x['seed']}.json",x)
    if dev:
        x=mat(rows(xs)); m=x.mean(0);b=min(FIXED,key=lambda i:m[i]);h=rel(x[:,FIXED+[9,11,12]].min(1).mean(),m[b])
        o=dict(best=NAMES[b],means=mean(x),headroom=h,gate_open=bool(h>=5));dump(d/'dev.json',o);print(o)
    if a.mode=='audit':
        o=summarize(xs,cfg['best']);dump(d/'audit.json',o);print(json.dumps(o))
if __name__=='__main__':main()
