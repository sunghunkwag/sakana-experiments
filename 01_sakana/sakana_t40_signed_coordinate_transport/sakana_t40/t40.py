import argparse, itertools, json, pathlib
import numpy as np

D=5
IDX=np.arange(D)
PERM=np.array(list(itertools.permutations(IDX)))
LEVELS=np.array([1,1.7,3,5,9])
NAMES=['raw','cos','clip','rank','half','sham','native','iso','oracle']
POOL=['raw','cos','clip','rank','half','iso']
FIXED=[n for n in NAMES if n not in ('oracle','sham')]

def qr(r):
    q,rmat=np.linalg.qr(r.normal(size=(D,D)))
    return q*np.sign(np.diag(rmat))

def fitmap(c):
    a=np.abs(c)[IDX,PERM].sum(1)
    p=PERM[np.argmax(a)]
    return np.eye(D)[p]*np.where(c[IDX,p]<0,-1,1)[:,None], int(np.sum(np.abs(a.max()-a)<1e-12))

def norm(z):
    return z/np.maximum(np.linalg.norm(z,axis=0),1e-12)

def clip(z):
    s=np.maximum(np.median(np.abs(z),axis=0),1e-12)
    return norm(np.clip(z/s,-2.4,2.4))

def rank(z):
    return np.argsort(np.argsort(z,axis=0,kind='stable'),axis=0)-(len(z)-1)/2

def loss(m,h,x):
    e=x.copy()
    for _ in range(8):
        e-=e@h@m
    return float(np.mean(np.sum((e@h)*e,axis=1))/np.mean(np.sum((x@h)*x,axis=1)))

def make(r,j,dev):
    phase=j//8
    c=int(r.integers(2))
    p=np.eye(D)[r.permutation(D)]*r.choice([-1,1],D)[:,None]
    q=p if phase<3 or j%2 else qr(r)
    s=qr(r)
    h0=(s*LEVELS)@s.T
    b=(s*(.8/LEVELS))@s.T
    h=q@h0@q.T
    x=r.normal(size=(7,D))
    y=x@q.T
    if phase<3:
        y+=r.normal(0,[.10,.25,.46][phase],y.shape)
        if phase==1 or phase==2:
            if c==0:
                for i in r.choice(7,1 if phase==1 else 2,replace=False):
                    y[i]+=r.normal(0,4 if phase==1 else 5,D)
            else:
                k=int(r.integers(D))
                y[:,k]*=0.30 if phase==1 else 0.15
                y[:,k]+=r.normal(0,.45,7)
    else:
        if j%2:
            y[:,1]=y[:,0]
        y+=r.normal(0,.20 if dev else .31,y.shape)
    return c,phase,p,q,b,h,x,y

def experiment(seed,dev):
    rg,rv,rt,rs=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    prev={c:np.zeros(len(POOL)) for c in range(2)}
    rows=[]
    for j in range(32):
        c,phase,p,q,b,h,x,y=make(rg,j,dev)
        cs=[y.T@x,norm(y).T@norm(x),clip(y).T@clip(x),rank(y).T@rank(x)]
        maps,multiplicity=zip(*(fitmap(a) for a in cs))
        sham,_=fitmap(y[rs.permutation(len(y))].T@x)
        m={n:u@b@u.T for n,u in zip(NAMES[:4],maps)}
        m['iso']=np.eye(D)*.2
        m['half']=(m['clip']+m['iso'])/2
        m['sham']=sham@b@sham.T
        m['native']=b
        m['oracle']=q@b@q.T
        v=rv.normal(size=(6,D)); t=rt.normal(size=(24,D))
        val={k:loss(m[k],h,v) for k in NAMES}
        ratio=np.log((np.array([val[k] for k in POOL])+1e-8)/(val['iso']+1e-8))
        chosen={}; out={k:loss(m[k],h,t) for k in NAMES}
        for arm,prior in [('carry',prev[c]),('wipe',np.zeros(len(POOL)))]:
            i1,i2=np.argsort(ratio+.35*prior,kind='stable')[:2]
            a,bname=POOL[i1],POOL[i2]
            weights=[1.,0.,.25,.5,.75]
            blend=[f*m[a]+(1-f)*m[bname] for f in weights]
            score=[loss(z,h,v) for z in blend]
            prior_t=[f*prior[i1]+(1-f)*prior[i2] for f in weights]
            real=np.log((np.array(score)+1e-8)/(val['iso']+1e-8))+.35*np.array(prior_t)
            i=int(np.argmin(real))
            chosen[arm]=[a,bname,weights[i]]
            out[arm]=loss(blend[i],h,t)
        prev[c]=.70*prev[c]+.30*np.clip(ratio,-3,3)
        rows.append(dict(episode=j,phase=phase,context=c,out=out,choices=chosen,
                         exact=[bool(np.array_equal(u,p)) for u in maps] if phase<3 else None,
                         coeff_fro=[float(np.linalg.norm(m[n]-m['oracle'])) for n in NAMES],
                         tied=list(multiplicity),validation=val))
    return dict(seed=seed,rows=rows)

def means(rows,ns): return {n:float(np.mean([r['out'][n] for r in rows])) for n in ns}
def rel(a,b): return 100*(1-a/b)
def save(p,data): p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
def summary(pp,ff):
    seeds=sorted(pp); keys=NAMES+['carry','wipe']
    rows=[r for s in seeds for r in pp[s]['rows']]
    phases=[means([r for r in rows if r['phase']==p],keys) for p in range(4)]
    contrasts=[]
    for s in seeds:
        rr=pp[s]['rows']
        early=means(rr[:8],keys); last=means(rr[-8:],keys)
        contrasts.append([rel(early['carry'],early['wipe']),rel(last['carry'],last['wipe']),rel(last['carry'],last[ff])])
    c=np.array(contrasts)
    ix=np.random.default_rng(405).integers(len(c),size=(20000,len(c)))
    ci=np.percentile(c[ix,1].mean(1),[2.5,97.5]).tolist()
    return dict(best_fixed=ff,phases=phases,all=means(rows,keys),
                invalid_split={mode:means([r for r in rows if r['phase']==3 and r['episode']%2==i],keys) for i,mode in enumerate(['dense','many_to_one'])},
                exact_by_phase=[np.mean([r['exact'] for r in rows if r['phase']==p],axis=0).tolist() for p in range(3)],
                number_changed=sum(r['choices']['carry']!=r['choices']['wipe'] for r in rows),
                blends={arm:sum(r['choices'][arm][2] not in (0,1) for r in rows) for arm in ['carry','wipe']},
                tasks=len(rows),contrasts=contrasts,late_vs_wipe_pp=float(c[:,1].mean()),
                late_vs_wipe_95=ci,growth_pp=float((c[:,1]-c[:,0]).mean()),
                joint=int(((c[:,1]>0)&(c[:,2]>0)).sum()),
                passes=bool(rel(phases[3]['carry'],phases[3]['wipe'])>=5 and rel(phases[3]['carry'],phases[3][ff])>=5 and ci[0]>0 and ((c[:,1]>0)&(c[:,2]>0)).sum()>=5 and (c[:,1]-c[:,0]).mean()>=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw')
    a=p.parse_args(); d=pathlib.Path(a.dir); d.mkdir(exist_ok=True)
    testp=np.eye(D)[[2,4,3,0,1]]*np.array([-1,1,-1,1,-1])[:,None]
    x=np.random.default_rng(17).normal(size=(18,D)); yt=x@testp.T
    fit,_=fitmap(norm(yt).T@norm(x))
    assert np.array_equal(testp,fit)
    s=qr(np.random.default_rng(17)); b=(s*(.8/LEVELS))@s.T; v=np.ones(D)
    assert np.allclose(fit@b@fit.T@v,fit@(b@(fit.T@v)))
    isdev=a.phase=='dev'
    seeds={'dev':range(1087,1090),'audit':range(1091,1097),'replay':[1091]}[a.phase]
    if not isdev:
        pilot=json.loads(pathlib.Path('raw/dev.json').read_text())
        assert pilot['pass_headroom'], 'audit is locked by pilot gate'
    result={}
    for seed in seeds:
        result[seed]=experiment(seed,isdev)
        save(d/f'{seed}.json',result[seed])
    if isdev:
        rows=[r for s in seeds for r in result[s]['rows']]
        fixed=means(rows,FIXED); ff=min(fixed,key=fixed.get)
        headroom=rel(np.mean([min(r['out'][k] for k in FIXED+['carry','wipe']) for r in rows]),fixed[ff])
        out=dict(best_fixed=ff,means=fixed,retrospective_headroom_pct=headroom,pass_headroom=bool(headroom>=10))
        save(d/'dev.json',out); print(json.dumps(out))
    if a.phase=='audit':
        out=summary(result,pilot['best_fixed']); save(d/'audit.json',out); print(json.dumps(out))
if __name__=='__main__': main()
