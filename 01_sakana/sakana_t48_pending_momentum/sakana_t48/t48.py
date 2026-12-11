import argparse,json,pathlib,itertools
import numpy as np
N=['immediate','reset','delay','confirm','two','project','sham','expire','carry','wipe']
C=np.array(list(itertools.product(range(8),repeat=2)))
D=6
def epi(r,noise,ph,dev):
    old=r.normal(size=D); shift=r.normal(0,1.0,D); bias=r.normal(0,2.5,D)
    typ=ph if ph<3 else int(r.integers(4))
    targets=np.tile(old,(18,1))
    if typ in (1,3):targets[6+(2 if typ==3 else 0):]+=shift
    if typ==3:targets[13:]-=shift*1.4
    y=targets+noise.normal(0,[.17,.21,.25,.26 if dev else .34][ph],targets.shape)
    for t in ([6,12] if typ==0 else [6,7,12,13,14] if typ==2 else [6,7,13] if typ==3 else []): y[t]+=bias
    flag=(r.random()<(.69 if typ in (0,2) else .31))
    tags=np.zeros(18,dtype=bool);tags[[6,12,13]]=1
    tags|=(r.random(18)<.055)
    q=np.linalg.qr(r.normal(size=(D,D)))[0]; h=(q*r.uniform(.65,1.55,D))@q.T
    W0=old+r.normal(0,.35,D)
    losses=[]; releases=[]
    for arm in range(8):
        w=W0.copy(); m=np.zeros(D); pending=None;wait=0;accepted=0; scores=[]
        for t in range(18):
            g=h@(w-y[t]); live=g; released=g*0
            if pending is not None:
                dot=float(pending@g/max(np.linalg.norm(g)*np.linalg.norm(pending),1e-10))
                if arm==4 and wait==0 and dot>.15 and not tags[t]:
                    wait=1
                else:
                    approve=(arm==2 or arm==6 or (arm in (3,5) and dot>.30) or (arm==4 and wait==1 and dot>.15))
                    if approve:
                        pp=pending if arm!=5 else g*max(0,pending@g/max(g@g,1e-10))
                        released=.42*pp;live=.58*g+released;accepted+=1
                    pending=None;wait=0
            if tags[t] and arm>=2:
                # Quarantined current gradient itself cannot enter this step.
                pending=g.copy();wait=0
                live=released
            elif tags[t] and arm==1:m*=0
            m=.57*m+.43*live
            w=w-.31*m
            if t>=6:scores.append((w-targets[t])@h@(w-targets[t])/D)
        losses.append(float(np.mean(scores)));releases.append(accepted)
    return int(flag),losses,releases
def exp(seed,dev):
    streams=[np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(4)]
    mem=np.zeros(len(C)); rows=[]
    for j in range(24):
        p=j//6
        su=[epi(*streams[:2],p,dev) for _ in range(4)]
        au=[epi(*streams[2:],p,dev) for _ in range(8)]
        ss=np.mean([[t[1][k[t[0]]] for k in C] for t in su],axis=0);ss-=ss.mean()
        i,k=int(np.argmin(ss+.4*mem)),int(np.argmin(ss));mem=.75*mem+.25*ss
        rows.append(dict(phase=p,choices=[C[i].tolist(),C[k].tolist()],
                 scores=[t[1]+[t[1][C[i,t[0]]],t[1][C[k,t[0]]]] for t in au],release=[t[2] for t in au]))
    return dict(seed=seed,rows=rows)
def mat(rows):return np.array([m for r in rows for m in r['scores']])
def mean(a):return dict(zip(N,a.mean(0)))
def rel(a,b):return 100*(1-a/max(b,1e-12))
def save(p,o):p.write_text(json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args()
    d=pathlib.Path(a.dir);d.mkdir(exist_ok=True);dev=a.mode=='dev'
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['open']
    xs=[exp(s,dev) for s in (range(1167,1170) if dev else range(1171,1177) if a.mode=='audit' else [1171])]
    for z in xs:save(d/f"{z['seed']}.json",z)
    rr=[r for z in xs for r in z['rows']]
    if dev:
        x=mat(rr);v=x.mean(0);i=int(np.argmin(v[:8]));h=rel(x[:,:8].min(1).mean(),v[i])
        out=dict(best=N[i],open=bool(h>=5),headroom=h,means=mean(x))
        save(d/'dev.json',out);print(out)
    if a.mode=='audit':
        i=N.index(cfg['best']); ph=[mat([r for r in rr if r['phase']==k]) for k in range(4)]
        ls=np.concatenate(ph[2:]);v=ls.mean(0);q=ph[0].mean(0)
        ss=[]
        for z in xs:
            e=mat(z['rows'][:12]).mean(0);l=mat(z['rows'][12:]).mean(0)
            ss.append([rel(e[-2],e[-1]),rel(l[-2],l[-1]),rel(l[-2],l[i])])
        s=np.array(ss);ci=np.percentile(s[np.random.default_rng(48).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
        grow=float((s[:,1]-s[:,0]).mean());joint=int(np.all(s[:,1:]>0,axis=1).sum())
        out=dict(best=cfg['best'],phases=[mean(x) for x in ph],late=mean(ls),narrow=bool(rel(q[3],q[2])>=5),growth=grow,joint=joint,ci=ci.tolist(),
         changed=sum(r['choices'][0]!=r['choices'][1] for r in rr),gain_wipe=rel(v[-2],v[-1]),gain_fixed=rel(v[-2],v[i]),
         meta=bool(rel(v[-2],v[-1])>=5 and rel(v[-2],v[i])>=5 and joint>=5 and grow>=2 and ci[0]>0))
        save(d/'audit.json',out);print(out)
if __name__=='__main__':main()
