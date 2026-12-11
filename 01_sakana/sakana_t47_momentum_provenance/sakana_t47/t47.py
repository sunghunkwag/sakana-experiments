import argparse,json,pathlib
import numpy as np
N=['keep','reset','scalar','clipped','drop_old','drop_new','tag','tag_swap','norm_old','norm_new','norm_tag','carry','wipe']
P=6
IDS=[0,1,2,4,5,6]
def rel(a,b):return 100*(1-a/max(b,1e-10))
def norm(v):return np.linalg.norm(v)
def task(r,n,p,dev):
    d=6; q=np.linalg.qr(r.normal(size=(d,d)))[0]
    base=r.normal(size=d); delta=r.normal(0,.82,d)
    wd=r.normal(0,.38,d); w0=base+wd
    m0=1.6*wd+n.normal(0,.22,d)
    kind=[0,1,2,int(r.integers(4))][p]
    tgt=base+delta if kind==1 or kind==3 else base
    evt=base+delta if kind==1 or kind==2 else base
    conf=r.random()<([.28,.83,.15,.45][kind] if p<3 else [.43,.59,.36,.49][kind])
    s=[.12,.15,.23,.25 if dev else .34][p]
    diag=r.uniform(.85,2.25,d)
    h=(q*diag)@q.T
    w=w0.copy(); m=m0.copy(); gs=[]
    for j in range(2):
        observed=evt+n.normal(0,s,d)
        if kind==2 and j==1 and p<3 and r.random()<.45: observed=base+n.normal(0,s,d)
        g=h@(w-observed); m=.81*m+.19*g
        gs.append(g);w=w-.19*m
    old=.81**2*m0
    new=.19*(.81*gs[0]+gs[1])
    assert np.allclose(m,old+new,atol=1e-12)
    observe=[]
    for i in range(4):
        center=base if kind==3 and i==0 else tgt
        if p==3 and kind==2 and i==1 and r.random()<.35:center=evt
        observe.append(center+n.normal(0,s*.60,d))
    den=max(.50,float((tgt-w0)@h@(tgt-w0)))
    def cost(v):
        v=v.copy();ww=w.copy();ls=[]
        for i,y in enumerate(observe):
            v=.75*v+.25*(h@(ww-y)); ww=ww-.32*v
            if i!=2: ls.append(float((tgt-ww)@h@(tgt-ww)/den))
        return float(np.mean(ls))
    x=.12*old+new
    y=old+.12*new
    z=x if conf else y
    fit=lambda u:m*norm(u)/max(norm(m),1e-12)
    arr=np.stack([m,m*0,.38*m,m*min(1.,.6/max(norm(m),1e-12)),x,y,z,y if conf else x,fit(x),fit(y),fit(z)])
    assert abs(norm(arr[8])-norm(x))<1e-9 and abs(norm(arr[9])-norm(y))<1e-9
    return int(conf),arr,np.array([cost(v) for v in arr]),cost
def exp(seed,dev):
    r=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    mem=np.zeros((2,P)); eye=np.eye(P); rows=[]
    for j in range(24):
        ph=j//6
        sup=[task(*r[:2],ph,dev) for _ in range(4)]
        val=[task(*r[2:],ph,dev) for _ in range(8)]
        sc=np.array([t[2][IDS] for t in sup]); a=sc.mean(0)
        def fit(t,z):return t[3](z@t[1][IDS])
        arms={}
        for arm,h in [('carry',np.mean([mem[t[0]] for t in sup],axis=0)),('wipe',np.zeros(P))]:
            i,k=np.argsort(a+.4*h,kind='stable')[:2]
            m=np.linspace(0,1,5)[:,None]
            w=m*eye[i]+(1-m)*eye[k]
            c=np.mean([[fit(t,z) for z in w] for t in sup],axis=0)+.4*(w@h)
            arms[arm]=w[np.argmin(c)]
        for f in range(2):
            s=sc[[t[0]==f for t in sup]]
            if s.size:
                u=s.mean(0);mem[f]=.76*mem[f]+.24*(u-u.mean())
        rows.append(dict(j=j,phase=ph,edits={k:u.tolist() for k,u in arms.items()},
             scores=[t[2].tolist()+[fit(t,z) for z in arms.values()] for t in val]))
    return dict(seed=seed,rows=rows)
def rows(xs):return [r for x in xs for r in x['rows']]
def mat(rs):return np.array([a for r in rs for a in r['scores']])
def means(x):return dict(zip(N,x.mean(0)))
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def summary(xs,best):
    rr=rows(xs);ms=[mat([r for r in rr if r['phase']==j]) for j in range(4)]
    ff=N.index(best);late=np.concatenate(ms[2:]);v=late.mean(0)
    rr1,rr2=ms[1].mean(0),ms[2].mean(0)
    gains=[rel(rr1[4],rr1[8]),rel(rr2[5],rr2[9])]
    s=[]
    for x in xs:
        e=mat(x['rows'][:12]).mean(0);l=mat(x['rows'][12:]).mean(0)
        s.append([rel(e[-2],e[-1]),rel(l[-2],l[-1]),rel(l[-2],l[ff])])
    s=np.array(s);g=float((s[:,1]-s[:,0]).mean()); joint=int(np.all(s[:,1:]>0,axis=1).sum())
    ci=np.percentile(s[np.random.default_rng(47).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    return dict(best=best,phases=[means(x) for x in ms],late=means(late),gain_norm=gains,narrow=bool(min(gains)>=5),growth=g,joint=joint,
     ci=ci.tolist(),carry_wipe=rel(v[-2],v[-1]),carry_fixed=rel(v[-2],v[ff]),edit_changes=sum(r['edits']['carry']!=r['edits']['wipe'] for r in rr),
     meta=bool(rel(v[-2],v[-1])>=5 and rel(v[-2],v[ff])>=5 and ci[0]>0 and g>=2 and joint>=5))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args()
    d=pathlib.Path(a.dir);d.mkdir(exist_ok=True)
    dev=a.mode=='dev';seeds=range(1157,1160) if dev else range(1161,1167) if a.mode=='audit' else [1161]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['gate_open']
    xs=[exp(s,dev) for s in seeds]
    for x in xs:dump(d/f"{x['seed']}.json",x)
    if dev:
        x=mat(rows(xs));v=x.mean(0);b=int(np.argmin(v[:11]))
        h=rel(x.min(1).mean(),v[b]);o=dict(headroom=h,gate_open=bool(h>=5),best=N[b],means=means(x))
        dump(d/'dev.json',o);print(o)
    if a.mode=='audit':
        o=summary(xs,cfg['best']);dump(d/'audit.json',o);print(json.dumps(o))
if __name__=='__main__':main()
