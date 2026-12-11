import argparse,json,pathlib,numpy as np
D=8; I=np.eye(D)
N=['none','full','half','endpoint','median','confidence','search','pool','sham_train','independent_diag','carry','wipe']
F=[0,1,2,3,4,5,6,7]
OPTIONS=[0,2,3,4,5,6]
def panel(r,n,C,w,noise):
    x=r.normal(size=(n,D))@C
    return x,x@w+r.normal(0,noise,n)
def fit(X,y,w):
    return np.linalg.solve(X.T@X/len(X)+.65*I,X.T@(y-X@w)/len(X))
def run_task(g,s,k,d):
    flag=int(g.integers(2));w=g.normal(0,.65,D)
    q=np.linalg.qr(g.normal(size=(D,D)))[0];a=g.normal(size=D);v=g.normal(size=D)
    mag=[.22,.66,.42,.39][k];true=w+mag*a
    C=(q*np.linspace(.54,1.5,D))@q.T
    train_bad=g.random()<[.66,.36,.60,.79][k]
    n=.10 if d else .14
    bias=train_bad*(1+.7*flag)*v
    X,Y=panel(s,12,C,true+bias,n)
    U,V=panel(s,12,C,true,n)
    # rotate bias independently and retain exact input/noise/energy in the alternate view.
    o=np.linalg.qr(g.normal(size=(D,D)))[0]
    f=[.25,.70,.95,.99][k]
    V0=V+U@(f*(o@bias))
    V=V0 if k<2 else V+U@(f*bias)
    cand=fit(X,Y,w)
    r=U@w-V;z=U@cand
    diff=r*r-(r+z)**2
    frac=float(np.clip(-(r@z)/max(z@z,1e-12),0,1))
    med=np.median(diff)
    confidence=diff.mean()-1.1*diff.std(ddof=1)/np.sqrt(len(diff))
    sham=np.mean((X@w-Y)**2-(X@(w+cand)-Y)**2)
    r0=U@w-V0
    scalars=[0.,1.,.5,float(diff.mean()>0),1. if med>.01 else .5 if med>-.02 else 0.,float(confidence>0),frac]
    pool=fit(np.concatenate([X,U]),np.r_[Y,V],w)
    acts=np.array([x*cand for x in scalars]+[pool,float(sham>0)*cand,float(np.mean(r0*r0-(r0+z)**2)>0)*cand])
    W=s.normal(size=(32,D))@C
    yy=W@(true-w); scale=max(.1,float(np.mean(yy**2)))
    def score(z):return float(np.mean((W@z-yy)**2)/scale)
    return flag,acts,np.array([score(z) for z in acts]),score
def simulate(seed,dev):
    r=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    rows=[];bank=np.zeros((2,len(OPTIONS)));E=np.eye(len(OPTIONS))
    for j in range(24):
        ph=j//6
        sup=[run_task(*r[:2],ph,dev) for _ in range(4)]
        rep=[run_task(*r[2:],ph,dev) for _ in range(8)]
        val=np.array([s[2][OPTIONS] for s in sup]);vm=val.mean(0); d={}
        for k,h in [('carry',np.mean([bank[x[0]] for x in sup],axis=0)),('wipe',np.zeros(len(OPTIONS)))]:
            a,b=np.argsort(vm+.4*h,kind='stable')[:2]
            alpha=np.linspace(0,1,5)[:,None]
            c=alpha*E[a]+(1-alpha)*E[b]
            loss=np.mean([[x[3](z@x[1][OPTIONS]) for z in c] for x in sup],axis=0)+.4*(c@h)
            d[k]=c[np.argmin(loss)]
        for f in range(2):
            vv=val[[s[0]==f for s in sup]]
            if vv.size:
                y=vv.mean(0);bank[f]=.74*bank[f]+.26*(y-y.mean())
        rows.append(dict(phase=ph,edits={k:v.tolist() for k,v in d.items()},scores=[np.r_[t[2],[t[3](z@t[1][OPTIONS]) for z in d.values()]].tolist() for t in rep]))
    return dict(seed=seed,rows=rows)
def mat(r):return np.array([s for a in r for s in a['scores']])
def rows(x):return [r for o in x for r in o['rows']]
def means(x):return dict(zip(N,x.mean(0)))
def rel(a,b):return 100*(1-a/max(b,1e-12))
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def summary(x,best):
    v=rows(x); phases=[mat([r for r in v if r['phase']==i]) for i in range(4)]
    p=phases[0];pm=p.mean(0);late=np.concatenate(phases[2:]);m=late.mean(0);b=N.index(best)
    reg=[(z>z[:,0:1]+1e-10).mean(0) for z in phases]
    cont=[]
    for s in x:
        a=mat(s['rows'][:12]).mean(0);c=mat(s['rows'][12:]).mean(0)
        cont.append([rel(a[-2],a[-1]),rel(c[-2],c[-1]),rel(c[-2],c[b])])
    z=np.array(cont);ci=np.percentile(z[np.random.default_rng(49).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    growth=float((z[:,1]-z[:,0]).mean()); j=int((np.all(z[:,1:]>0,axis=1)).sum())
    return dict(best=best,phases=[means(z) for z in phases],late=means(late),worsening=[dict(zip(N,r)) for r in reg],
         narrow=bool(rel(pm[6],pm[1])>=10 and reg[0][6]<=.5*reg[0][1]),gains=[rel(m[-2],m[-1]),rel(m[-2],m[b])],ci=ci.tolist(),growth=growth,joint=j,
         promoted=bool(rel(m[-2],m[-1])>=5 and rel(m[-2],m[b])>=5 and ci[0]>0 and growth>=2 and j>=5),
         changes=sum(r['edits']['carry']!=r['edits']['wipe'] for r in v))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args();d=pathlib.Path(a.dir);d.mkdir(exist_ok=True)
    dev=a.mode=='dev';ids=range(1177,1180) if dev else range(1181,1187) if a.mode=='audit' else [1181]
    if not dev:
        conf=json.loads(pathlib.Path('raw/dev.json').read_text());assert conf['open']
    x=[simulate(s,dev) for s in ids]
    for z in x:save(d/f"{z['seed']}.json",z)
    if dev:
        z=mat(rows(x));m=z.mean(0);i=min(F,key=lambda i:m[i]);h=rel(z[:,F+[10,11]].min(1).mean(),m[i])
        o=dict(best=N[i],open=bool(h>=5),headroom=h,means=means(z));save(d/'dev.json',o);print(o)
    if a.mode=='audit':
        o=summary(x,conf['best']);save(d/'audit.json',o);print(o)
if __name__=='__main__':main()
