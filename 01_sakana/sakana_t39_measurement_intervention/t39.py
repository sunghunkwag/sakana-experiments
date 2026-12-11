from pathlib import Path
import sys,json
import numpy as np
from t37 import r,verify
D=8;N=18;T=22
A=('carry','wipe','fixed','even','contrast','robust','sham','norm','single','oracle')
def fixture(seed,e,path,aud):
 g=r(seed,e,path);q=int(r(seed,e,4).integers(3));ph=e//8 if aud else 0
 x=g.normal(size=(T,N,D)); xt=g.normal(size=(120,D))
 if aud:
  x=.81*x+.35*np.roll(x,1+q,axis=-1);xt=.81*xt+.35*np.roll(xt,1+q,axis=-1)
 w=g.normal(size=D);w/=np.linalg.norm(w)
 v=g.normal(size=D);v-=.8*(w@v)*w;v/=np.linalg.norm(v)
 y=x@w; n=(x@v)*(1.15+.17*q)
 a=(.32 if ph==0 else (-.38 if ph==1 else .15))
 y1=y+(1+a)*n+g.normal(0,.16,y.shape)
 y2=y+(-1+a)*n+g.normal(0,.16,y.shape)
 if ph==2:
  ri=g.normal(size=D);ri/=np.linalg.norm(ri)
  y1+=.95*y+.48*(x@ri);y2-=.30*y
 for v0 in [y1,y2]:
  j=g.random(v0.shape)<(.035+.035*ph);v0[j]+=2.1*g.normal(size=int(j.sum()))
 flip=g.integers(0,2,y.shape).astype(bool); mask=(1-2*flip.astype(int)); perm=g.permutation(mask.ravel()).reshape(mask.shape)
 return q,(x,y,np.where(flip,y2,y1),np.where(flip,y1,y2),mask,perm,xt,xt@w,n)
def train(s,k,frozen):
 x,y,a,b,t,sh,xt,yt,n=s;w=np.zeros(D);cl=0;mask=[]
 for i,xx in enumerate(x):
  pred=xx@w; ev=.5*(a[i]+b[i]); od=.5*t[i]*(a[i]-b[i]); od0=.5*sh[i]*(a[i]-b[i])
  def grad(l):return xx.T@np.clip(pred-l,-1.5,1.5)/N
  base=grad(ev);rob=.5*(grad(a[i])+grad(b[i]));clean=grad(y[i]);one=grad(a[i])
  v=xx.T@od/N
  evc=xx.T@(ev-ev.mean())/N
  tilt=float(np.clip((evc@v)/(1.e-9+v@v),-.65,.65))
  P=[base,grad(ev-.32*od),grad(ev+.32*od),grad(ev-.72*tilt*od),
     grad(ev-(.32 if tilt>.20 else 0)*od),grad(ev-(.30 if tilt>.16 else (-.30 if tilt<-.16 else 0))*od),
     .55*rob+.45*grad(ev-.32*od),grad(ev-(.30 if abs(tilt)>.21 else .10)*od),
     grad(ev-.45*tilt*od)]
  nv=np.linalg.norm(P[frozen])/(1.e-10+np.linalg.norm(base))
  controls=[base,P[1],rob,grad(ev-.32*od0),nv*base,one,clean]
  u=P[k] if k<9 else controls[k-9]
  w-=.18*np.clip(u,-1.4,1.4);cl+=int(sum(abs(u)>1.4))
  mask.append((float(np.mean((od-n[i])**2)),float(np.mean((ev-y[i])**2))))
 return dict(loss=float(np.mean((xt@w-yt)**2)/(.10+np.mean(yt**2))),clips=cl,diag=np.mean(mask,axis=0).tolist())
def dev():
 a=np.zeros((3,9))
 for s in range(1077,1080):
  for e in range(8):
   q,z=fixture(s,e,4,False);a[q]+=[train(z,k,1)['loss'] for k in range(9)]
 return np.argmin(a,axis=1).tolist()
def run(s,F):
 h=np.zeros((3,9));n=h.copy()+2;z=[]
 for e in range(24):
  q,v=fixture(s,e,19,True);qq,t=fixture(s,e,20,True);assert q==qq
  p=F[q];pool=np.array([j for j in range(9)if j!=p]);row={}
  for arm in A:
   if arm in A[:2]:
    b=r(s,e,55).gumbel(size=len(pool))
    if arm=='carry':b+=7*(h[q,pool]/n[q,pool]+.1/np.sqrt(n[q,pool]))
    c=[p,*pool[np.argsort(-b)[:4]].tolist()];ls=[train(v,j,p)['loss']for j in c]
    i=int(np.argmin(ls));k=c[i]if ls[i]<.995*ls[0] else p
    if arm=='carry':
     for j,l in zip(c[1:],ls[1:]):h[q,j]+=np.clip((ls[0]-l)/(.04+ls[0]),-.7,.7);n[q,j]+=1
   else:k=p if arm=='fixed' else 9+A[3:].index(arm);c=[];ls=[]
   row[arm]=[k,c,ls,train(t,k,p)]
  z.append(row)
 return dict(seed=s,arms=A,dev=F,rows=z)
if __name__=='__main__':
 verify(Path(sys.argv[1]));F=dev()
 for s in map(int,sys.argv[3:]):
  assert 1081<=s<=1086
  with (Path(sys.argv[2])/f'{s}.json').open('x')as f:json.dump(run(s,F),f,sort_keys=True,separators=(',',':'))
