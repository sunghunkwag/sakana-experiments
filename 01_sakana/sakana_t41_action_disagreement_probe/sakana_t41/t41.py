import argparse, itertools, json, pathlib
import numpy as np

D=4
I=np.eye(D)
SYM=np.array([I[list(p)] for p in [(0,1,2,3),(1,0,2,3),(0,1,3,2),(1,0,3,2)]])
PAIR=np.triu_indices(4,1)
PROBE=np.array([[1,-1,0,0],[0,0,1,-1],[1,-1,1,-1],[1,-1,-1,1],[1,0,0,0],[0,0,1,0],[2,-2,1,-1],[1,-1,2,-2]],float)
PROBE/=np.linalg.norm(PROBE,axis=1)[:,None]
BASIS=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[.25,.25,.25,.25]])
KEYS=['map','action','nmap','naction','average','balanced','random','posterior','forced','iso','oracle','carry','wipe']
FIXED=KEYS[:10]

def normalize(a):
    return a/np.maximum(a.max(axis=0,keepdims=True),1e-12)

def fixture():
    x=np.array([[1,1,2,2],[2,2,7,7]])
    assert np.all(x@SYM.transpose(0,2,1)==x)
    b=np.diag([.12,.12,.19,.07])
    g=np.array([2,3,0,1])
    u=SYM@b@SYM.transpose(0,2,1)@g
    assert np.allclose(u[0],u[1]) and not np.allclose(u[0],u[2])

def task(r,noise_r,random_r,phase,dev):
    ctx=int(r.integers(2))
    frame=I[r.permutation(D)]*r.choice([-1,1],D)[:,None]
    maps=frame@SYM
    perm=r.permutation(len(maps)); maps=maps[perm]
    true=int(r.integers(4))
    p=maps[true]
    # Public soft near-tie cue, informative but deliberately not conclusive.
    prior=r.normal(0,.13 if phase<2 else .35,4)
    prior[true]+=.25
    prior=np.exp(prior-prior.max()); prior/=prior.sum()
    q=p
    if phase==3 and r.random()<.65:
        theta=r.uniform(.20,1.15)*r.choice([-1,1])
        aa,bb=r.choice(D,2,replace=False)
        rot=I.copy(); rot[aa,aa]=rot[bb,bb]=np.cos(theta)
        rot[bb,aa]=np.sin(theta); rot[aa,bb]=-np.sin(theta)
        q=p@rot
    spectrum=np.array([1.1,8.5,2.1,4.8]) if r.random()<.5 else np.array([3.1,6.8,1.0,9.0])
    if r.random()<.5: spectrum=spectrum[[2,3,0,1]]
    if r.random()<.20: spectrum[r.integers(2)*2:][:2]=3.5
    b=np.diag(np.minimum(.83/spectrum,.22))
    target=q@np.diag(spectrum)@q.T
    ref=q@b@q.T
    g0=r.normal(size=4)
    sl=slice(0,2) if r.random()<.5 else slice(2,4)
    g0[sl]*=.10 if phase==0 else .30
    g=p@g0
    e=np.linalg.solve(target,g)
    proto=maps@b@maps.transpose(0,2,1)@g
    gold=ref@g
    iso=.18*g
    predictions=np.einsum('kij,tj->tki',maps,PROBE)
    delta=predictions[:,PAIR[0]]-predictions[:,PAIR[1]]
    d2=np.sum(delta**2,axis=-1)
    action_d2=np.sum((proto[PAIR[0]]-proto[PAIR[1]])**2,axis=-1)
    pprod=prior[PAIR[0]]*prior[PAIR[1]]
    sig2=np.full(8,.52**2)
    if phase:
        variance=np.array([1.50,.62,1.25,1.04,.83,.76,1.45,.86])
        if ctx: variance=variance[[1,0,2,3,5,4,7,6]]
        sig2*=variance**2
    actual=sig2.copy()
    if phase>=2:
        actual=actual*(1.10 if dev else 1.38)**2
        actual[[0,6] if ctx else [1,7]]*=2.0
    meas=PROBE@q.T+noise_r.normal(size=(8,D))*np.sqrt(actual)[:,None]
    if phase>=2:
        bad=noise_r.random((8,1))<(0.07 if dev else .14)
        meas+=bad*noise_r.standard_t(4,size=(8,D))*.60
    discr=lambda x:1-np.exp(-x)
    z1=discr(d2/(8*.52**2)); z2=discr(d2/(8*sig2[:,None]))
    f=normalize(np.array([z1@pprod,z1@(pprod*action_d2),z2@pprod,z2@(pprod*action_d2)]).T)
    diff=np.sum((predictions-meas[:,None])**2,axis=-1)/sig2[:,None]
    logw=np.log(prior)[None,:]-.5*diff
    post=np.exp(logw-logw.max(1,keepdims=True)); post/=post.sum(1,keepdims=True)
    reject=diff.min(1)>13.28
    acts=post@proto
    acts[reject]=iso
    candidates=np.concatenate([acts,[prior@proto,proto[np.argmax(prior)],iso,gold]],axis=0)
    residual=e-candidates
    loss=np.sum((residual@target)*residual,axis=1)/(e@target@e)
    err=np.sum((candidates-gold)**2,axis=1)/max(gold@gold,1e-12)
    pred_map=np.r_[post.argmax(1),prior.argmax(),prior.argmax(),-1,true]
    return (ctx,f,loss,err,np.r_[reject,[False,False,True,False]],pred_map==true,bool(q is p),int(random_r.integers(8)))

def pick(t,w): return int(np.argmax(t[1]@w))
def num(t,j):
    return [float(t[2][j]),float(t[3][j]),bool(t[4][j]),bool(t[5][j]) if t[6] and j!=10 else None]
def score(ts,w):
    return float(np.mean([t[2][pick(t,w)] for t in ts]))
def experiment(seed,dev):
    streams=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    prev=np.zeros((2,5)); rows=[]
    for gen in range(24):
        phase=gen//6
        support=[task(*streams[:3],phase,dev) for _ in range(4)]
        audit=[task(*streams[3:],phase,dev) for _ in range(8)]
        opts={}
        rawcost=np.array([score(support,w) for w in BASIS])
        centered=rawcost-rawcost.mean()
        for arm,history in [('carry',np.mean([prev[t[0]] for t in support],axis=0)),('wipe',np.zeros(5))]:
            i,k=np.argsort(centered+.4*history,kind='stable')[:2]
            a,b=BASIS[i],BASIS[k]
            weights=np.array([1.,0.,.25,.5,.75])
            cands=weights[:,None]*a+(1-weights[:,None])*b
            val=np.array([score(support,w) for w in cands])
            j=int(np.argmin(val+.4*(weights*history[i]+(1-weights)*history[k])))
            opts[arm]=cands[j]
        for c in range(2):
            sc=[t for t in support if t[0]==c]
            if sc:
                v=np.array([score(sc,w) for w in BASIS]); prev[c]=.75*prev[c]+.25*(v-v.mean())
        trials=[]
        for t in audit:
            js=[pick(t,w) for w in BASIS]+[2,t[7],8,9,10,11,pick(t,opts['carry']),pick(t,opts['wipe'])]
            trials.append(dict(ids=js,out=[num(t,j) for j in js]))
        rows.append(dict(gen=gen, phase=phase, expressions={k:v.tolist() for k,v in opts.items()},
                         support_cost=rawcost.tolist(),audit=trials))
    return dict(seed=seed,rows=rows)

def matrix(rows):return np.array([[x[0] for x in t['out']] for r in rows for t in r['audit']])
def means(rows):
    data=[t['out'] for r in rows for t in r['audit']]
    def get(i,j):return just if (just:=[v[i][j] for v in data if v[i][j] is not None]) else [float('nan')]
    return {n:{k:float(np.mean(get(i,j))) for j,k in enumerate(['loss','action_error','fallback','map_accuracy'])} for i,n in enumerate(KEYS)}
def rel(a,b):return 100*(1-a/b)
def dump(path,x):path.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def summary(data,best):
    rows=sum([x['rows'] for x in data],[])
    early=matrix([r for r in rows if r['phase']<=1]).mean(0)
    late=matrix([r for r in rows if r['phase']>=2]).mean(0)
    cb,wb,ff=[KEYS.index(i) for i in ('carry','wipe',best)]
    g=[]
    for s in data:
        m=matrix(s['rows'][:12]).mean(0); n=matrix(s['rows'][12:]).mean(0)
        g.append([rel(m[cb],m[wb]),rel(n[cb],n[wb]),rel(n[cb],n[ff])])
    c=np.array(g); ci=np.percentile(c[np.random.default_rng(41).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    joint=int(np.sum((c[:,1]>0)&(c[:,2]>0)))
    growth=float(np.mean(c[:,1]-c[:,0]))
    narrow=means([r for r in rows if r['phase']<3])
    ns=narrow['naction']; ms=narrow['nmap']
    phases=[means([r for r in rows if r['phase']==p]) for p in range(4)]
    for tbl in [narrow,*phases]:
        tbl['iso']['map_accuracy']=None
    return dict(phases=phases,inclass=narrow,late={k:float(v) for k,v in zip(KEYS,late)},
                late_vs_wipe_pct=rel(late[cb],late[wb]),late_vs_fixed_pct=rel(late[cb],late[ff]),
                pair_ci=ci.tolist(),growth_pp=growth,joint=joint,per_seed=g,
                narrow_pass=bool(rel(ns['loss'],ms['loss'])>=2 and rel(ns['action_error'],ms['action_error'])>=2 and ns['fallback']-ms['fallback']<=.05),
                recursive_pass=bool(rel(late[cb],late[wb])>=3 and rel(late[cb],late[ff])>=3 and joint>=5 and ci[0]>0 and growth>=2),
                probe_choice_changes=sum(t['ids'][-1]!=t['ids'][-2] for r in rows for t in r['audit']),
                expression_changes=sum(r['expressions']['carry']!=r['expressions']['wipe'] for r in rows))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw')
    a=p.parse_args(); d=pathlib.Path(a.dir);d.mkdir(exist_ok=True)
    fixture()
    dev=a.mode=='dev'; seeds=range(1097,1100) if dev else range(1101,1107) if a.mode=='audit' else [1101]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['opened'], 'Audit locked by pilot'
    rec=[experiment(s,dev) for s in seeds]
    for y in rec:dump(d/f"{y['seed']}.json",y)
    if dev:
        mat=matrix(sum([x['rows'] for x in rec],[])); v=mat.mean(0)
        j=int(np.argmin(v[:10])); head=rel(mat[:,:7].min(1).mean(),v[j])
        z=dict(best_fixed=KEYS[j],means={k:float(x) for k,x in zip(KEYS,v)},headroom_pct=head,opened=bool(head>=4))
        dump(d/'dev.json',z); print(z)
    elif a.mode=='audit':
        out=summary(rec,cfg['best_fixed']);dump(d/'audit.json',out)
        print(json.dumps(out))
if __name__=='__main__':main()
