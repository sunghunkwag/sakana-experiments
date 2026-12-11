import json,sys
from pathlib import Path
import numpy as np
from t37 import r,make as base,verify,D,N,T
A=('carry','wipe','fixed','mean','shuffle','zero','atten','matched','random','oracle')
def prep(seed,e,t,a):
 q,z=base(seed,e,t,a); x,y,u,v,xx,yt,sh,cm=z
 ph=e//8 if a else 1
 ins=(.85 if ph else 0)*cm*x[:,:,(0 if ph<2 else 1)]
 return q,(x,y,u+ins,v+ins,xx,yt,sh)
def helpers(x,a,b,g):
 perms=[]
 for j in (0,1):
  for half in (np.arange(N//2),np.arange(N//2,N)):
   z=x[half,j];bins=z>np.median(z); chosen=half.copy()
   for f in (0,1):
    idx=half[bins==f];chosen[bins==f]=g.permutation(idx)
   lab=((a+b)*.5)[chosen]
   # Center within half; regrouped label remains associated with proxy band, not item.
   perms.append((x[half]-x[half].mean(0)).T@(lab-lab.mean())/len(half))
 return np.array(perms)
def scenarios(f,seed,e,tag):
 x,y,a,b,xx,yt,sh=f
 H=np.array([helpers(x[j],a[j],b[j],r(seed,e,tag,j))for j in range(T)])
 W=r(seed,e,tag,63).normal(size=(T,D))
 W/=np.maximum(1e-9,np.linalg.norm(W,axis=1,keepdims=True))
 return (f,H,W)
def train(task,k,anchor):
 z,H,W=task;x,y,a,b,t,yt,sh=z;w=np.zeros(D);clipped=0;frac=[]
 for j,xx in enumerate(x):
  p=xx@w
  def gr(a):return xx.T@np.clip(p-a,-1.5,1.5)/N
  u=gr(a[j]);v=gr(b[j]);M=.5*(u+v)
  shuf=.5*(u+gr(b[j,sh[j]]));zero=.5*(u+gr(np.zeros(N)));clean=gr(y[j])
  hv=H[j].reshape((2,2,D));comb=hv.mean(1)
  ok=(hv[:,0]*hv[:,1]).sum(1)>0
  def project(v):
   s=float(v@M);return v*s/(1e-8+float(v@v))
  if ok.any():
   i=int(np.argmax(np.where(ok,np.linalg.norm(comb,axis=1),-1))); v=comb[i]; pr=project(v)
   # Null covariance uses target (negative gradient sign), so add it when subtracting its influence.
   sub=M+.36*v
  else:v=np.zeros(D);pr=v;sub=M
  alt=[sub,M-.68*pr,M-.36*pr,.65*sub+.35*M,
       M-.55*project(comb[0]) if ok[0] else M,
       M-.55*project(comb[1]) if ok[1] else M,M-.90*pr,M+.22*v]
  ratio=np.linalg.norm(alt[anchor])/(1e-10+np.linalg.norm(M))
  controls=[M,shuf,zero,.7*M,ratio*M,
            M+np.linalg.norm(alt[anchor]-M)*W[j],clean]
  d=alt[k] if k<8 else controls[k-8]
  clipped+=int(np.sum(abs(d)>1.4));frac.append(np.linalg.norm(d)/(1e-10+np.linalg.norm(M)))
  w-=.19*np.clip(d,-1.4,1.4)
 return [float(np.mean((t@w-yt)**2)/(.10+np.mean(yt**2))),int(clipped),float(np.mean(frac))]
def dev():
 s=np.zeros((3,8))
 for seed in range(1067,1070):
  for e in range(8):
   q,f=prep(seed,e,4,False);z=scenarios(f,seed,e,44)
   s[q]+=[train(z,k,1)[0]for k in range(8)]
 return np.argmin(s,axis=1).tolist()
def run(seed,F):
 h=np.zeros((3,8));c=h.copy()+2
 out=[]
 for e in range(24):
  q,v=prep(seed,e,5,True);qq,y=prep(seed,e,6,True);assert q==qq
  val=scenarios(v,seed,e,55);audit=scenarios(y,seed,e,66);p=F[q];P=np.array([k for k in range(8)if k!=p]);rec={}
  for arm in A:
   if arm in ('carry','wipe'):
    z=r(seed,e,33).gumbel(size=len(P))
    if arm=='carry':z+=7*(h[q,P]/c[q,P]+.10/np.sqrt(c[q,P]))
    C=[p,*P[np.argsort(-z)[:4]].tolist()];L=[train(val,k,p)[0]for k in C]
    j=int(np.argmin(L));k=C[j] if L[j]<.995*L[0] else p
    if arm=='carry':
     for j,l in zip(C[1:],L[1:]):h[q,j]+=np.clip((L[0]-l)/(.04+L[0]),-.7,.7);c[q,j]+=1
   else:C=[];L=[];k=p if arm=='fixed' else 8+list(A[3:]).index(arm)
   rec[arm]=[k,C,L,train(audit,k,p)]
  out.append(rec)
 return dict(seed=seed,arms=A,frozen=F,out=out)
if __name__=='__main__':
 verify(Path(sys.argv[1]));F=dev()
 for s in map(int,sys.argv[3:]):
  assert 1071<=s<=1076
  with (Path(sys.argv[2])/f'{s}.json').open('x')as f:json.dump(run(s,F),f,sort_keys=True,separators=(',',':'))
