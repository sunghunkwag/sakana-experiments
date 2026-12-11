import sys,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
from t21 import train,fixture,rng,pair,D
MODES=('carry','wipe','fixed','diverse','sham','none')
DEV=((0,0,0,5,0),(2,0,1,5,2),(3,0,3,0,2))
AUD=((0,0,2,5,0),(0,1,0,5,1),(2,2,1,3,2))
def witness(b,s,i,k):
    g=rng(s,i,801,k)
    z=g.normal(size=(12,D))
    w=g.normal(size=z.shape)*.5
    H=(np.geomspace(.2,8,D) if k==2 else np.ones(D))
    grad=H*z if k!=3 else np.zeros_like(z)
    m=(-grad if k==1 else .65*grad)+g.normal(size=grad.shape)*.22
    n=grad/(.25+abs(grad)*.5)
    p=g.normal(size=grad.shape)*.4
    t=(grad,m,n,p,w,np.zeros_like(w))
    u=np.clip(pair(pair(t[b[2]],t[b[3]],b[0]),t[b[4]],b[1]),-2,2)
    if k==3:return -float((u*u).mean())
    z1=z-.12*u
    return float(np.mean(np.clip(((z*z-z1*z1)*H).sum(1)/((z*z*H).sum(1)+1e-8),-.5,.5)))
def candidates(b,s,i):
    g=rng(s,i,901);pool=set()
    while len(pool)<8:
        a=list(b)
        for j in g.choice(5,int(g.integers(1,4)),replace=False):
            a[j]=int(g.integers(4 if j<2 else 6))
        if tuple(a)!=b:pool.add(tuple(a))
    return sorted(pool)
def table(s,st,n):
    out=[]
    for t in range(n):
        i=t+st*167;c=t%3;b=(AUD if st==1 else DEV)[c]
        f=fixture(s,i,9 if st==1 else 0)
        if st==1:
            x,y=f
            # Row-wise heteroscedastic reweighting preserves the task's underlying regression map.
            amp=np.where(x[:,:,:1]*x[:,:,1:2]>1.,1.55,.82);f=x*amp,y*amp
        v=candidates(b,s,i); rr=np.asarray([train(z,f)[:2] for z in [b,*v]])
        gain=100*(rr[:1]-rr[1:])/rr[:1]
        W=np.array([[witness(z,s,i,k) for z in v] for k in range(4)])
        rank=np.argsort(np.argsort(W,axis=1,kind='stable'),axis=1,kind='stable')
        def top(x):return np.argsort(-x,kind='stable')[:2].tolist()
        chosen=[top(x) for x in W]+[top(rank.mean(0)),top(rank.mean(0)[rng(s,i,540).permutation(8)]),rng(s,i,329).choice(8,2,replace=False).tolist()]
        out.append(dict(c=c,parent=b,child=v,witness=W.tolist(),val=gain[:,0].tolist(),test=gain[:,1].tolist(),short=chosen))
    return out
def pick(r,k):
    p=r['short'][k]; j=max(p,key=lambda x:r['val'][x])
    return j if r['val'][j]>.5 else None
def val(r,k,metric):
    j=pick(r,k);return r[metric][j] if j is not None else 0.
def run(s,p):
    d=table(s,0,24);v=table(s,2 if p else 1,24 if p else 48)
    prior={};fixed={}
    for c in range(3):
        rr=[r for r in d if r['c']==c]
        prior[c]=np.array([np.mean([val(r,k,'val') for r in rr]) for k in range(4)])
        fixed[c]=max(range(5),key=lambda k:sum(val(r,k,'test') for r in rr))
    mem={c:[q.copy()*3,np.full(4,3.)] for c,q in prior.items()}
    out=[]
    for r in v:
        c=r['c'];a,n=mem[c];j=int(np.argmax(a/n+7/np.sqrt(n)))
        tags=dict(carry=j,wipe=int(np.argmax(prior[c])),fixed=fixed[c],diverse=4,sham=5,none=6)
        a[j]+=val(r,j,'val');n[j]+=1
        row=dict(r,arms={},oracle=max(val(r,k,'test') for k in range(5)))
        good={i for i in range(8) if r['val'][i]>.5 and r['test'][i]>.5}
        for m in MODES:
            k=tags[m];sl=r['short'][k]
            row['arms'][m]=dict(panel=k,selected=pick(r,k),gain=val(r,k,'test'),
                false_excluded=len(good-set(sl)),useful=len(good),fits=3,micro=384,failed=sum(int(r["val"][q]<=.5) for q in sl))
        out.append(row)
    return dict(seed=s,pilot=p,development=d,trace=out)
if __name__=='__main__':
    root=Path(sys.argv[2]);p='--pilot' in sys.argv
    if not p:assert json.loads(Path('pilot_summary.json').read_text())['headroom']>2
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            x=(d/f).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(x)).encode()+b'\x00'+x).hexdigest()==h
    with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
