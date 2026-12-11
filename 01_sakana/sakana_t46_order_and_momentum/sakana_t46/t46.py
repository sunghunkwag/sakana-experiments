import argparse,itertools,json,pathlib
import numpy as np
D=6
LAY=['AABB','ABAB','ABBA','BAAB','BABA','BBAA','xxBB']
N=LAY+['random','gate','inverted','carry','wipe']
CAND=np.array(list(itertools.product(range(7),repeat=2)))
FIX=list(range(10))
def event(w,m,order,a,H,y):
    w=w.copy();m=m.copy()
    for c in order:
        if c=='A':m=a*m
        elif c=='B':
            g=H@(w-y);m=.81*m+.19*g
            w=w-.18*m
    return w,m
def future(w,m,H,y):
    return w-.30*(.74*m+.26*(H@(w-y)))
def fixture():
    h=np.eye(D);w=np.ones(D);m=np.arange(D,dtype=float);y=np.zeros(D)
    a,b=event(w,m,'AABB',1.,h,y);c,d=event(w,m,'BBAA',1.,h,y)
    assert np.array_equal(a,c) and np.array_equal(b,d)
    a,b=event(w,m,'AABB',.30,h,y);c,d=event(w,m,'BBAA',.30,h,y)
    assert not np.allclose(a,c) and not np.allclose(b,d)
def task(r,n,sh,p,dev):
    base=r.normal(size=D); wd=r.normal(size=D)*.34
    w=base+wd; m=1.4*wd+r.normal(0,.16,D)
    drift=r.normal(0,.84,D)
    if p==0:
        truth=base;evt=base;alarm=r.random()<.13
    elif p==1:
        truth=base+drift;evt=truth;alarm=r.random()<.88
    elif p==2:
        truth=base;evt=base+drift;alarm=r.random()<.82
    else:
        k=r.integers(3)
        truth=base+drift if k else base
        evt=base+drift if k==0 or k==1 else base
        alarm=r.random()<(.63 if k==1 else .50)
    h=np.diag(r.uniform(.80,2.3,D)); test=np.diag(r.uniform(.7,2.1,D))
    s=[.10,.12,.20,.24 if dev else .33][p]
    event_target=evt+n.normal(0,s,D)
    future_target=truth+n.normal(0,s*.55,D)
    if p>=2:event_target[int(n.integers(D))]+=float(n.standard_t(5)*s)
    zero=w-truth
    den=max(.35,float((zero@test)@zero))
    loss=lambda k:float(((k-truth)@test)@(k-truth)/den)
    f=lambda ww,mm:loss(future(ww,mm,h,future_target))
    pre=[];out=[];states=[]
    for o in LAY:
        ww,mm=event(w,m,o,.30 if alarm else .67,h,event_target)
        states.append((ww,mm))
        pre.append(loss(ww));out.append(f(ww,mm))
    opts=[int(sh.integers(7)),0 if alarm else 6,6 if alarm else 0]
    cross=[f(states[i][0],states[j][1]) for i,j in [(0,0),(0,5),(5,0),(5,5)]]
    return int(alarm),np.r_[out,[out[i] for i in opts]],pre,cross
def scores(ss):
    m=np.array([[t[1][c[t[0]]] for c in CAND] for t in ss])
    return m.mean(0)
def exp(seed,dev):
    r=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    hist=np.zeros(len(CAND)); rows=[]
    for j in range(24):
        p=j//6
        sup=[task(*r[:3],p,dev) for _ in range(4)]
        aud=[task(*r[3:],p,dev) for _ in range(8)]
        s=scores(sup); center=s-s.mean()
        i=int(np.argmin(center+.42*hist)); k=int(np.argmin(center))
        hist=.75*hist+.25*center
        rows.append(dict(j=j,phase=p,edit=[CAND[i].tolist(),CAND[k].tolist()],
            audit=[dict(alarm=t[0],before=t[2],cross=t[3],points=np.r_[t[1],t[1][CAND[i,t[0]]],t[1][CAND[k,t[0]]]].tolist()) for t in aud]))
    return dict(seed=seed,rows=rows)
def rows(xs):return [r for x in xs for r in x['rows']]
def cases(rs):return [t for r in rs for t in r['audit']]
def mat(rs):return np.array([t['points'] for t in cases(rs)])
def out(x):return dict(zip(N,x.mean(0)))
def rel(a,b):return 100*(1-a/max(b,1e-12))
def dump(path,o):path.write_text(json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n')
def summary(xs,fix):
    rs=rows(xs); phase=[[r for r in rs if r['phase']==i] for i in range(4)]; v=[mat(p) for p in phase]
    x=np.concatenate(v[2:]).mean(0); idx=N.index(fix)
    a=[]
    for s in xs:
        early=mat(s['rows'][:12]).mean(0); late=mat(s['rows'][12:]).mean(0)
        a.append([rel(early[-2],early[-1]),rel(late[-2],late[-1]),rel(late[-2],late[idx])])
    a=np.array(a);g=float((a[:,1]-a[:,0]).mean());j=int(((a[:,1]>0)&(a[:,2]>0)).sum())
    ci=np.percentile(a[np.random.default_rng(46).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    cross=[np.mean([t['cross'] for t in cases(z)],axis=0).tolist() for z in phase]
    vl=v[1].mean(0)
    return dict(phases=[out(y) for y in v],ci=ci.tolist(),joint=j,growth=g,late=dict(zip(N,x)),cross=cross,
      immediate=[np.mean([t['before'] for t in cases(z)],axis=0).tolist() for z in phase],
      narrow=bool(rel(vl[0],vl[5])>=5 and abs(rel(cross[1][0],cross[1][1]))>=2),
      meta=bool(rel(x[-2],x[-1])>=5 and rel(x[-2],x[idx])>=5 and ci[0]>0 and j>=5 and g>=2),
      late_vs_fixed=rel(x[-2],x[idx]),late_vs_wipe=rel(x[-2],x[-1]),changed=sum(r['edit'][0]!=r['edit'][1] for r in rs),best=fix)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args();fixture()
    d=pathlib.Path(a.dir);d.mkdir(exist_ok=True)
    dev=a.mode=='dev'; seeds=range(1147,1150) if dev else range(1151,1157) if a.mode=='audit' else [1151]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['gate_open']
    xs=[exp(s,dev) for s in seeds]
    for x in xs:dump(d/f"{x['seed']}.json",x)
    if dev:
        ma=mat(rows(xs)); m=ma.mean(0);b=min(FIX,key=lambda i:m[i])
        # Hindsight can choose any available ordering per case, is diagnostic, not deployable.
        margin=rel(ma[:,:7].min(1).mean(),m[b])
        o=dict(best=N[b],headroom=margin,gate_open=bool(margin>=5),means=out(ma));dump(d/'dev.json',o);print(o)
    if a.mode=='audit':
        o=summary(xs,cfg['best']);dump(d/'audit.json',o);print(json.dumps(o))
if __name__=='__main__':main()
