import numpy as np,sys,json,hashlib,subprocess
from pathlib import Path
D=9; N=18; T=24
A=('carry','wipe','cyclic','fixed','mean','intersection','single','sham','oracle')
def r(s,*k):return np.random.default_rng(np.random.SeedSequence([s,*k]))
def make(s,e,tag,a):
 g=r(s,e,tag); q=int(r(s,e,3).integers(3)); ph=e//8 if a else 0
 x=g.normal(size=(T,N,D));t=g.normal(size=(120,D))
 if a:x=.82*x+.43*np.roll(x,1+q,axis=-1);t=.82*t+.43*np.roll(t,1+q,axis=-1)
 w=g.normal(size=D);w=w/np.linalg.norm(w)
 v=g.normal(size=D);v=v/np.linalg.norm(v)
 y=x@w;z=(x@v)*(1.+q*.2)
 noise=g.normal(0,.35,(2,T,N)); common=g.random((T,1))<([0,.48,.72][ph] if a else .10)
 ma=g.random((T,N))<.41;mb=~ma if q!=2 else g.random((T,N))<.41
 one=y+noise[0]+np.where(common,1.25*z,1.8*z*ma)
 two=y+noise[1]+np.where(common,1.25*z,-1.8*z*mb)
 sh=np.array([g.permutation(N)for _ in range(T)])
 return q,(x,y,one,two,t,t@w,sh,common)
def fit(d,k):
 x,y,a,b,t,yt,sh,cm=d; w=np.zeros(D);diag=np.zeros((2,4))
 for i,(xx,l,h) in enumerate(zip(x,a,b)):
  p=xx@w
  grad=lambda v:xx.T@np.clip(p-v,-1.5,1.5)/N
  u,v=grad(l),grad(h if k!=10 else h[sh[i]])
  # diagnostic clean gradients are detached from the decision; only oracle uses them.
  z=grad(y[i]);m=.5*(u+v)
  sig=np.sign(u)==np.sign(v); inter=np.where(sig,np.sign(u)*np.minimum(abs(u),abs(v)),0)
  dot=float(u@v)
  pc=m-.5*min(dot,0)*(v/(float(v@v)+1e-8)+u/(float(u@u)+1e-8))
  co=dot/(1e-8+np.linalg.norm(u)*np.linalg.norm(v))
  ref=(u if np.linalg.norm(u)<np.linalg.norm(v) else v)
  g=[m,inter,pc,.6*m+.4*inter,pc if co<.05 else m,inter if co<.25 else m,
     .5*ref+.5*m, m if co<.25 else .5*m+.5*inter, .60*pc+.40*inter,u,m,z][k]
  bucket=int(cm[i,0])
  disagree=(abs(z)>.025)
  diag[bucket]+=[int(np.sum(sig & (np.sign(u)!=np.sign(z)) & disagree)),
                 int(np.sum(disagree & (abs(g)<.15*abs(z)))),int(np.sum(disagree)),1]
  w-=.19*np.clip(g,-1.4,1.4)
 return dict(loss=float(np.mean((t@w-yt)**2)/(.10+np.mean(yt**2))),metrics=diag.astype(int).tolist())
def dev():
 j=np.zeros((3,9))
 for s in range(1057,1060):
  for e in range(8):
   q,f=make(s,e,4,False)
   j[q]+=[fit(f,k)['loss'] for k in range(9)]
 return np.argmin(j,axis=1).tolist()
def run(s,F):
 prior=np.zeros((3,9));num=np.ones((3,9))*2;out=[]
 for e in range(24):
  q,V=make(s,e,5,True);qt,Y=make(s,e,6,True);assert qt==q
  p=F[q];pool=np.array([k for k in range(9)if k!=p]);row={}
  for arm in A:
   if arm in A[:3]:
    z=r(s,e,55).gumbel(size=len(pool));c=[]
    if arm=='carry':z+=6*(prior[q,pool]/num[q,pool]+.1/np.sqrt(num[q,pool]))
    ids=np.argsort(-z)[:4] if arm!='cyclic' else (e+np.arange(4))%len(pool)
    c=[p,*pool[ids].tolist()];ls=[fit(V,k)['loss'] for k in c]
    j=int(np.argmin(ls));k=c[j]if ls[j]<.995*ls[0] else p
    if arm=='carry':
     for j,l in zip(c[1:],ls[1:]):
      prior[q,j]+=np.clip((ls[0]-l)/(.03+ls[0]),-.7,.7);num[q,j]+=1
   else:k={'fixed':p,'mean':0,'intersection':1,'single':9,'sham':10,'oracle':11}[arm];c=[];ls=[]
   row[arm]=dict(k=k,c=c,val=ls,test=fit(Y,k))
  out.append(row)
 return dict(seed=s,arms=A,dev=F,rows=out)
def verify(root):
 for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
  d=root/k
  assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
  for f,h in v['blobs'].items():
   b=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
if __name__=='__main__':
 verify(Path(sys.argv[1]));F=dev()
 for s in map(int,sys.argv[3:]):
  assert 1061<=s<=1066
  with (Path(sys.argv[2])/f'{s}.json').open('x')as f:json.dump(run(s,F),f,sort_keys=True,separators=(',',':'))
