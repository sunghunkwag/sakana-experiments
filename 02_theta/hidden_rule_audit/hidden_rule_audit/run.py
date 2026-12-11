import argparse,json,numpy as np,pathlib
Z=np.array([0,0,1,1]);B=np.array([0,1,0,1])
DZ=Z[:,None]!=Z[None,:];DB=B[:,None]!=B[None,:]
N=['frozen','ema','two','fixed_low','fixed_med','fixed_high','carry','wipe','oracle']
def transition(h,j):
    # Bias turn-on and turn-off differ; j learns the onset only.
    v=np.where(B==0,j,.27)
    return np.where(DZ,h,1-h)*np.where(DB,v[:,None],1-v[:,None])
def gen(seed):
    r=np.random.default_rng(seed); rows=[]
    for ph in range(4):
      for ep in range(6):
        z=int(r.integers(2));b=0
        rr=[]
        for t in range(80):
          switch=t>0 and r.random()<[.035,.06,.028,.083][ph]
          z^=int(switch)
          flip=r.random()<(.22 if b else [.016,.07,.13,.12][ph]);b^=int(flip)
          src=int(t%4==0)
          shared=int(b and (not src or ph==3))
          y=z^shared^int(r.random()<(.11 if src else .17))
          cue=int(r.integers(2))
          rr.append((z,b,src,y,switch,cue))
        rows.append(rr)
    return rows
def simulate(seed):
    rows=gen(seed); acc=np.full((4,4,len(N)),0.); cnt=np.zeros((4,4))
    pv=np.array([.47,.03,.47,.03])
    prior=np.array([.045,.065]); bank=prior.copy()
    A=np.stack([transition(h,j) for h,j in [(0.,0.),(0.,0.),(.05,0.),(.025,.025),(.055,.075),(.11,.14),(.045,.065),(.045,.065),(0.,0.)]])
    T=A.copy()
    for ep,row in enumerate(rows):
        ph=ep//6;ps=np.tile(pv,(len(N),1));ps[2]=[.5,0,.5,0]
        ht=np.stack([bank,prior]); ema=.5; lag=100
        for t,(z,b,src,y,sw,cue) in enumerate(row):
            if sw:lag=0
            T[6]=transition(*ht[0]);T[7]=transition(*ht[1])
            pred=(ps[:,None,:]@T)[:,0,:]
            s=(pred[:,2:].sum(axis=1)>.5).astype(int);s[0]=0;s[1]=ema>.5;s[-1]=z
            # Predict the correct action using cue, then only observe whether own chosen action got reward.
            action=s^cue; reward=(action==(y^cue)); rec=(action^cue)^(~reward)
            ok=action==(z^cue)
            ix=[0]+([1] if lag<4 else [])+([2] if b else [])+([3] if sw and z==0 else [])
            for k in ix:acc[ph,k]+=ok;cnt[ph,k]+=1
            target=(Z ^ (B if not src else 0))[None,:]
            err=.11 if src else .17
            pd=np.where(rec[:,None]==target,1-err,err)
            assert np.all(rec==y)
            ema=.78*ema+.22*y
            mass=ps[:,:,None]*T*pd[:,None,:]
            m=mass.sum((1,2)); ps=mass.sum(1)/m[:,None]
            for j,k in enumerate([6,7]):
                post=mass[k]/m[k]
                h=(post*DZ).sum()
                jump=(post*DB*(B==0)[:,None]).sum()/max(1e-9,post[B==0].sum())
                ht[j]=np.clip(.962*ht[j]+.033*np.array([h,jump])+.005*prior,.008,.28)
            lag+=1
        bank=ht[0]
    return acc,cnt
def run(ids):
    o=[simulate(i) for i in ids];return np.stack([v[0] for v in o]),np.stack([v[1] for v in o])
def summary(a,b,best):
    phase=a.sum(0)/b.sum(0)[:,:,None]
    late=a[:,2:,0].sum(1)/b[:,2:,0].sum(1)[:,None];early=a[:,:2,0].sum(1)/b[:,:2,0].sum(1)[:,None]
    d=np.stack([late[:,6]-late[:,7],late[:,6]-late[:,best]],axis=1)
    rr=np.random.default_rng(117).integers(len(a),size=(10000,len(a)))
    ci=np.percentile(d[rr].mean(1),[2.5,97.5],axis=0)
    growth=float(d[:,0].mean()-(early[:,6]-early[:,7]).mean())
    return dict(names=N,best=N[best],phases=phase.tolist(),late=late.mean(0).tolist(),gain=d.mean(0).tolist(),growth=growth,ci=ci.tolist(),promoted=bool(min(d.mean(0))>=.02 and min(ci[0])>0 and growth>=.02))
def main():
    p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();d=pathlib.Path(a.out);d.mkdir(exist_ok=True)
    av,bv=run(range(4100,4108)); score=av[:,2:,0].sum((0,1));best=int(score[:6].argmax())
    x,b=run(range(4200,4264))
    ans=summary(x,b,best)
    (d/'raw.json').write_text(json.dumps(dict(success=x.tolist(),counts=b.tolist(),dev=av.tolist(),dev_counts=bv.tolist()),sort_keys=True))
    (d/'summary.json').write_text(json.dumps(ans,sort_keys=True,indent=2))
    print(json.dumps(ans))
if __name__=='__main__':main()
