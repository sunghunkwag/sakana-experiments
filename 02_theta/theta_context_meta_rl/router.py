import argparse,json,time,itertools
from pathlib import Path
import numpy as np
import torch
import base,trial
D=256
K=8
E=14
ACT=['frozen','dense','pca','theta','random_rank','adapter','replay','meta_theta','meta_pca','shuffle','random','scratch']
def make(seed):
    rr=np.random.default_rng(seed+19377)
    f=rr.normal(0,.85,(10,D));b=rr.normal(0,.40,D)
    xmat=np.empty((2,7,2,3,8,D))
    for idx in itertools.product(range(2),range(7),range(2),range(3),range(8)):
        k,x,c,p,t=idx
        xmat[idx]=np.tanh(np.r_[base.features(x,2*c-1,p,t),2*k-1]@f+b)/np.sqrt(D)
    return xmat
def env(t,ctx): 
    e=base.env(t)
    return (e[0],e[0] if ctx==0 else -e[0],*e[2:],ctx)
def clone(w):return [w.copy(),np.zeros((2,2,3))]
def roll(S,e,r,F,grad=True):
    w,add=S
    cue,goal,slip,trap,pen,boost,k=e;c=int(cue>0)
    pos=3;p=1; rr=[]; acc=0.
    for t in range(8):
      x=F[k,pos,c,p,t]
      mo=base.soft(w@x+add[k,c])
      a=min(int(np.searchsorted(np.cumsum(mo),r[t,0],side='right')),2)
      mv=[-1,1,2][a]
      if r[t,1]<slip:mv=-1 if r[t,2]<.5 else 1
      nx=int(np.clip(pos+mv,0,6))
      ret=-.045-.07*(a==2)-pen*(nx==trap)+boost*goal*(nx-pos)/2
      done=nx==(6 if goal==1 else 0)
      if done:ret+=2
      acc+=ret
      if grad: mo[a]-=1;rr.append((-mo,x,ret))
      pos=nx;p=a
      if done:break
    if not grad:return acc
    g=np.zeros_like(w); h=np.zeros(3); ret=0.
    for a,x,y in reversed(rr):
        ret=y+.92*ret;u=(ret-.25)*a;g+=u[:,None]*x;h+=u
    return acc,g/len(rr),h/len(rr)
def step(S,k,c,g,h,action,V,F,W0):
    w,add=S
    if action==2:
      add[k,c]=np.clip(add[k,c]+.29*h,-8,8)
      return
    if action==1:
      a=g.flatten();g=(V.T@(V@a)).reshape(3,D)
    if action==3:
      xp=F[0].reshape(-1,D)[::8]
      cue_index=np.tile(np.repeat(np.arange(2),3),7)
      dx=base.soft(xp@W0.T)-base.soft(xp@w.T+add[0,cue_index])
      g=g+.35*dx.T@xp/len(xp)
    w[:]=np.clip(w+.43*g,-5,5)
def src(seed,F):
    w=[];ds=[]
    for t in range(701,713):
      S=clone(np.zeros((3,D))); e=env(t,0)
      for j,r in enumerate(base.streams(seed,t,1,54)):
          _,g,h=roll(S,e,r,F);step(S,0,int(e[0]>0),g,h,0,None,F,S[0])
          if j in (9,19,29,39,53):ds.append(S[0].flatten().copy())
      w.append(S[0].copy())
    m=np.mean(w,axis=0); y=np.stack(ds); _,_,v=np.linalg.svd(y-y.mean(0),full_matrices=False)
    return m,v[:K]
def chart(p,w,B):
    key='classifier.out_proj.weight'
    s=torch.tensor(w,dtype=torch.float32)
    x=p.prepare_state({key:s})[0];n=int(x.mask.any(-1).sum());assert n==3
    pos=x.pos[:n];sig={k:v[:n] for k,v in x.signals.items()}
    t=[p.tokenizer.tokenize({key:s})[0]]
    for sign in (1,-1):
      t.extend(p.tokenizer.tokenize({key:s+sign*.20*torch.tensor(z.reshape(3,D),dtype=torch.float32)})[0] for z in B)
    with torch.no_grad():
      z=torch.stack(p.model.encode(t,[pos]*len(t),signals=[sig]*len(t),batch_size=4));d=z[1:K+1]-z[K+1:]
      _,sv,v=torch.linalg.svd(d.flatten(1),full_matrices=False)
      assert sv.min()>1e-8
      U=v.reshape(K,3,-1)
      vals=torch.cat([z[:1],z[0]+.09*U,z[0]-.09*U])
      sig={k:v.unsqueeze(0).expand(len(vals),*v.shape) for k,v in sig.items()}
      u=p.model.decode(vals,pos,signals=sig,batch_size=4)
      J=(u[1:K+1]-u[K+1:]).flatten(1)/.18
      _,sv2,V=torch.linalg.svd(J,full_matrices=False)
      assert sv2.min()>1e-8
      return V.double().numpy(), float((u[0]-s).norm()/s.norm())
def state(j,k,last):return (int(j>=4)+int(j>=9),k,int(last>=0)+int(last>=1))
def train_meta(seed,V,F,w):
    q=np.zeros((3,2,3,4));r=np.random.default_rng(seed+1241)
    for cy in range(3):
      S=clone(w)
      for t in range(721,739):
        k=int(t>=730); e=env(t,k); pr=None; last=0.
        for j,rr in enumerate(base.streams(seed,t,20+cy,E)):
          s=state(j,k,last)
          ret,g,h=roll(S,e,rr,F)
          if pr is not None:
              q[pr]+=.13*(ret+.78*q[s].max()-q[pr])
          a=int(r.integers(4)) if r.random()<.30 else int(np.argmax(q[s]))
          step(S,k,int(e[0]>0),g,h,a,V,F,w); pr=s+(a,);last=ret
        # Charge the terminal action a next-response sample for credit.
        ret=roll(S,e,base.streams(seed,t,25+cy,1)[0],F,False)
        q[pr]+=.13*(ret-q[pr])
    return q
def check(S,e,F,seed,t,tag):
    return float(np.mean([roll(S,e,r,F,False) for r in base.streams(seed,t,tag,12)]))
def audit(name,F,w0,V,q,seed):
    S=clone(w0 if name!='scratch' else np.zeros_like(w0));rr=np.random.default_rng(seed+12232)
    rows=[]; before=None; after=None
    for j,t in enumerate(range(761,785)):
      k=int(8<=j<20); e=env(t,k);last=0.
      if j==8:before=np.mean([check(S,env(i,0),F,seed,i,60) for i in range(761,769)])
      if j==20:after=np.mean([check(S,env(i,0),F,seed,i,60) for i in range(761,769)])
      zero=check(S,e,F,seed,t,41); acts=[]
      for i,r in enumerate(base.streams(seed,t,31,E)):
        s=state(i,k,last)
        if name=='shuffle':s=(s[0],1-s[1],(s[2]+1)%3)
        ret,g,h=roll(S,e,r,F);last=ret
        if name.startswith('meta_') or name=='shuffle':a=int(np.argmax(q[s]))
        elif name=='random':a=int(rr.integers(4))
        else:a={'frozen':-1,'dense':0,'pca':1,'theta':1,'random_rank':1,'adapter':2,'replay':3,'scratch':0}[name]
        if a>=0:step(S,k,int(e[0]>0),g,h,a,V,F,w0)
        acts.append(a)
        if i==3:four=check(S,e,F,seed,t,41)
      rows.append(dict(zero=zero,four=four,final=check(S,e,F,seed,t,42),phase=k,acts=acts))
    mids=rows[8:20]
    return dict(rows=rows,old_before=float(before),old_after=float(after),drop=float(before-after),
      reversal=float(np.mean([x['final'] for x in mids])),early=float(np.mean([x['four'] for x in mids])),
      zero_first=rows[0]['zero'])
def save(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('checkpoint');ap.add_argument('--out',default='router/raw');a=ap.parse_args();torch.set_num_threads(3)
    d=Path(a.out);d.mkdir(exist_ok=True,parents=True);model=trial.setup(a.checkpoint);runs=[]
    for seed in (61,71,83):
      F=make(seed); assert F.shape==(2,7,2,3,8,D)
      w,V=src(seed,F);T,err=chart(model,w,V); R=np.linalg.qr(np.random.default_rng(seed+3).normal(size=(3*D,K)))[0].T
      q0=train_meta(seed,V,F,w);q1=train_meta(seed,T,F,w)
      x=dict(err=err,arms={})
      for k in ACT:
        B=T if k in ('theta','meta_theta','shuffle','random') else R if k=='random_rank' else V
        x['arms'][k]=audit(k,F,w,B,q0 if k=='meta_pca' else q1,seed)
      save(d/f'{seed}.json',x);runs.append(x)
    z={k:{f:float(np.mean([x['arms'][k][f] for x in runs])) for f in ('reversal','early','drop','old_before','old_after','zero_first')} for k in ACT}
    best=max(ACT[:7],key=lambda k:z[k]['reversal'])
    out=dict(means=z,best=best,rec_errors=[x['err'] for x in runs],theta_minus_pca=[x['arms']['theta']['reversal']-x['arms']['pca']['reversal'] for x in runs],theta_minus_random=[x['arms']['theta']['reversal']-x['arms']['random_rank']['reversal'] for x in runs], meta_minus_best=[x['arms']['meta_theta']['reversal']-x['arms'][best]['reversal'] for x in runs])
    out['meta_promoted']=bool(z['meta_theta']['reversal']-z[best]['reversal']>=.03 and z['meta_theta']['reversal']-z['shuffle']['reversal']>=.03 and sum(v>0 for v in out['meta_minus_best'])>=2 and z['meta_theta']['drop']<=z[best]['drop']+.03)
    save(d/'summary.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
