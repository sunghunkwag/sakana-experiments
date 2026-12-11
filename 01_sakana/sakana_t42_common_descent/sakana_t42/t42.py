import argparse, itertools, json, pathlib
import numpy as np
D=4
L=8.
I=np.eye(D)
S=np.array([I[list(p)] for p in [(0,1,2,3),(1,0,2,3),(0,1,3,2),(1,0,3,2)]])
FACES={m: [np.array(i) for k in range(1,m+1) for i in itertools.combinations(range(m),k)] for m in range(1,5)}
NAMES=['mode','post','halfpost','uniform','axis','full','top3','top2','anchor','noop','oracle','carry','wipe']
BASE=[0,1,2,4,5,6,7]
FIXED=list(range(10))

def hull(G):
    best=None; bval=float('inf')
    for ix in FACES[len(G)]:
        X=G[ix]
        if len(ix)==1: p=X[0]
        else:
            AA=(X[1:]-X[0]).T
            u=np.linalg.lstsq(AA,-X[0],rcond=1e-10)[0]
            w=np.r_[1-u.sum(),u]
            if np.min(w)<-1e-9: continue
            p=w@X
        norm=p@p
        if norm<bval: best,bval=p,norm
    assert best is not None and np.min(G@best)>=bval-1e-8
    return best

def fixture():
    a=np.array([[2.,1,0,0],[-2.,1,0,0],[0.,1,1,0],[0.,1,0,1]])
    assert np.allclose(hull(a),[0,1,0,0])
    assert np.allclose(hull(np.array([a[0],-a[0]])),0)
    assert np.allclose(hull(np.tile(a[0],(4,1))),a[0])

def pack(t,d):
    G,g,H,scale=t[2:6]
    pen=d@H@d
    loss=float(1+(-2*g@d+pen)/scale)
    bound=float((2*np.min(G@d)-L*(d@d))/scale)
    improved=1-loss
    violation=t[6] and bool(bound>improved+1e-8)
    return [loss,bound,bool(violation),bool(loss>1+1e-10),bool(d@d>1e-12)]

def task(r,prior_r,phase,dev):
    flag=int(r.integers(2))
    u0=r.normal(size=D)
    u=np.array([(u0[0]+u0[1])/2]*2+[(u0[2]+u0[3])/2]*2)
    v=u0-u
    # More conflict in later regimes, with a public ambiguity flag.
    g0=( [1.20,.50,.40,.38][phase]*(1+.55*flag)*u
          +[.70,1.10,1.30,1.30][phase]*v )
    frame=I[r.permutation(D)]*r.choice([-1,1],D)[:,None]
    maps=(frame@S)[r.permutation(4)]; idx=int(r.integers(4)); P=maps[idx]
    target=P; valid=True
    if phase==3 and r.random()<.65:
        # A rotation inside, or across, ambiguity pairs: generally noncommuting with swaps.
        a,b=r.choice(D,2,replace=False); angle=r.uniform(.65,2.7)*r.choice([-1,1])
        W=I.copy(); W[a,a]=W[b,b]=np.cos(angle); W[a,b]=np.sin(angle); W[b,a]=-np.sin(angle)
        target=P@W; valid=False
    # Broadly biased/excessively confident estimates on the later shifted regimes.
    z=prior_r.normal(0,[.30,.54,.94,1.00][phase],4)
    biased=(phase>=2 and prior_r.random()<(.25 if dev else .65))
    guess=int(prior_r.choice([i for i in range(4) if i!=idx])) if biased else idx
    z[guess]+=[2.0,1.50,1.45,1.66][phase]
    prob=np.exp(z-z.max()); prob/=prob.sum()
    C=maps@g0; g=target@g0
    q,_=np.linalg.qr(r.normal(size=(D,D))); spec=np.array([.80,2.0,4.5,8.0])
    H=target@((q*spec)@q.T)@target.T
    scale=max(float(g@np.linalg.solve(H,g)),1e-12)
    ii=np.argsort(-prob)
    post=prob@C
    signs=np.sign(C)
    axis=np.where(np.all(signs==signs[0],axis=0),signs[0]*np.min(np.abs(C),axis=0),0)
    full=hull(C)
    h3=hull(C[ii[:3]]); h2=hull(C[ii[:2]])
    dd=np.array([C[ii[0]],post,.5*post,np.mean(C,axis=0),axis,full,h3,h2,.50*h2+.50*full,np.zeros(D),g])/L
    return flag,dd,C,g,H,scale,valid

def lossvec(tasks):
    return np.array([[pack(t,d)[0] for d in t[1]] for t in tasks])
def score(tasks,w):
    return float(np.mean([pack(t,w@t[1])[0] for t in tasks]))

def experiment(seed,dev):
    rngs=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    bank=np.zeros((2,len(BASE))); B=np.eye(11)[BASE]
    rows=[]
    for j in range(24):
        phase=j//6
        sup=[task(*rngs[:2],phase,dev) for _ in range(4)]
        replay=[task(*rngs[2:],phase,dev) for _ in range(8)]
        raw=lossvec(sup)[:,BASE]; obj=raw.mean(0); rel=obj-obj.mean()
        opts={}
        for arm,pri in [('carry',np.mean([bank[t[0]] for t in sup],axis=0)),('wipe',np.zeros(len(BASE)))]:
            ids=np.argsort(rel+.4*pri,kind='stable')[:2]
            a,b=B[ids]
            f=np.array([1.,0.,.25,.50,.75])
            cand=f[:,None]*a+(1-f[:,None])*b
            costs=np.array([score(sup,w) for w in cand])+.4*(f*pri[ids[0]]+(1-f)*pri[ids[1]])
            opts[arm]=cand[int(np.argmin(costs))]
        for c in range(2):
            v=raw[np.array([t[0]==c for t in sup])]
            if v.size:
                o=v.mean(0); bank[c]=.75*bank[c]+.25*(o-o.mean())
        rows.append(dict(gen=j,phase=phase,expressions={a:w.tolist() for a,w in opts.items()},
                        audit=[dict(valid=t[6],metrics=[pack(t,d) for d in t[1]]+[pack(t,w@t[1]) for w in opts.values()]) for t in replay]))
    return dict(seed=seed,rows=rows)

def allrows(xs): return [r for x in xs for r in x['rows']]
def mat(rows,valid=None):
    return np.array([x['metrics'] for r in rows for x in r['audit'] if valid is None or x['valid']==valid],dtype=float)
def rel(x,y):return 100*(1-x/y)
def stats(p):
    arr=p.mean(axis=0)
    return {k:{n:float(v) for n,v in zip(['loss','mean_lower_bound','violations','worsening','nonzero'],a)} for k,a in zip(NAMES,arr)}
def summarize(data,best):
    rows=allrows(data); late=[r for r in rows if r['phase']>=2]
    fx=NAMES.index(best); ci=np.array([[rel(mat(y).mean(0)[-2,0],mat(y).mean(0)[i,0]) for i in [-1,fx]]
                for x in data for y in [x['rows'][:12],x['rows'][12:]]]).reshape(-1,2,2)
    c=ci[:,1,0]
    iv=np.percentile(c[np.random.default_rng(42).integers(6,size=(20000,6))].mean(1),[2.5,97.5])
    v=mat(rows,True); o=mat(rows,False)
    f=v[:,5]; p=v[:,1]; a=mat(late).mean(0)[:,0]
    growth=float(np.mean(ci[:,1,0]-ci[:,0,0]))
    joint=int(np.sum(np.all(ci[:,1,:]>0,axis=1)))
    passed=bool(f[:,3].mean()<=.001 and f[:,2].sum()==0 and p[:,3].mean()>0 and f[:,3].mean()<=.5*p[:,3].mean() and f[:,4].mean()>=.90)
    return dict(best=best,valid_cases=len(v),invalid_cases=len(o),valid=stats(v),invalid=stats(o),late=stats(mat(late)),
                phases=[stats(mat([r for r in rows if r['phase']==i])) for i in range(4)],
                early_late_per_seed=ci.tolist(),late_vs_wipe=rel(a[-2],a[-1]),late_vs_fixed=rel(a[-2],a[fx]),
                ci=iv.tolist(),growth_pp=growth,joint=joint,narrow_pass=passed,
                rsi_pass=bool(rel(a[-2],a[-1])>=3 and rel(a[-2],a[fx])>=3 and joint>=5 and iv[0]>0 and growth>=2),
                changes=sum(r['expressions']['carry']!=r['expressions']['wipe'] for r in rows))
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw')
    a=p.parse_args();d=pathlib.Path(a.dir);d.mkdir(exist_ok=True);fixture()
    dev=a.mode=='dev'
    seeds=range(1107,1110) if dev else range(1111,1117) if a.mode=='audit' else [1111]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['gate_open']
    data=[experiment(s,dev) for s in seeds]
    for x in data:dump(d/f"{x['seed']}.json",x)
    if dev:
        m=mat(allrows(data))[:,:,0]; idx=min(FIXED,key=lambda i:m[:,i].mean())
        head=rel(m[:,FIXED+[-2,-1]].min(1).mean(),m[:,idx].mean())
        out=dict(best=NAMES[idx],headroom_pct=head,gate_open=bool(head>=5),means=dict(zip(NAMES,m.mean(0))))
        dump(d/'dev.json',out);print(out)
    if a.mode=='audit':
        out=summarize(data,cfg['best']);dump(d/'audit.json',out)
        print({k:v for k,v in out.items() if k not in ['valid','invalid','late','phases']})
if __name__=='__main__':main()
