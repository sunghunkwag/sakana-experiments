import sys,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
MODES=('raw','syntax','fixed','wipe','carry','exact')
PARENTS=((0,0,0,3),(1,0,0,3),(0,1,1,4),(1,2,1,3))
DOM={d:np.array(list(itertools.product(range(-d,d+1),range(-2,3),range(-4,5)))) for d in (1,2,4)}
def rng(seed,*tag):return np.random.default_rng(np.random.SeedSequence([seed,*tag]))
def clip(x,v):return np.clip(x,-v,v)
def trans(rule,state):
    a,b,c,k=rule
    g,m,w=np.moveaxis(np.asarray(state),-1,0)
    h=clip(g,k)
    if a==0: z=h
    elif a==1:z=h+m
    elif a==2:z=h-m
    elif a==3:z=np.where(h*m<0,h,0)
    elif a==4:z=np.where(abs(h)>=abs(m),h,m)
    else:z=clip(h,1)
    if b==1:z=np.sign(z)
    elif b==2:z=np.where(abs(z)>=2,np.sign(z),0)
    elif b==3:z=clip(z,2)
    if c==0:nm=clip(h,2)
    elif c==1:nm=clip(g,2)
    elif c==2:nm=clip(m+h,2)
    else:nm=clip(m-h,2)
    return np.stack((clip(w+z,4),nm),axis=-1)
def table(rule):return trans(rule,DOM[4]).reshape(9,5,9,2)
def fit(t,fixture,b):
    obs,target=fixture
    m=np.zeros(len(target),dtype=int);w=m.copy()
    for i in range(obs.shape[1]):
        g=clip(obs[:,i]-w,b)
        w,m=t[g+4,m+2,w+4].T
    return float(np.mean((w-target)**2)+.10)
def fixture(seed,e,tag,audit,M):
    g=rng(seed,e,tag);n=6 if tag==6 else 16
    phase=e//8 if audit else e//4
    target=g.integers(-4,5,n)
    clean=np.repeat(target[:,None],24,axis=1)
    if phase==2:clean[:,8:16]=-clean[:,8:16]
    errors=g.choice([-3,-2,-1,0,1,2,3],size=clean.shape,p=(.07,.1,.16,.34,.16,.1,.07))
    if audit:errors+=g.choice([-3,0,3],size=clean.shape,p=(.11,.78,.11))
    if M==1:errors=np.sign(errors)
    return (clip(clean+errors,6),target)
def proposals(p,seed,e):
    g=rng(seed,e,77);xs=[]
    sizes=(6,4,4,4)
    for i in range(36):
        r=list(p if i<18 else xs[int(g.integers(i))])
        fields=([3] if i%5 in (0,1) else [2] if i%5==2 else [int(g.integers(4))])
        for j in fields:r[j]=int(g.integers(sizes[j]))+(j==3)
        xs.append(tuple(r))
    return xs
def keys(i,j):return tuple(sorted((i,j)))
def search(mode,p,cand,M,valid,store,T):
    total=4200; rem=total; history={}; ordered=[]; scores={}; counters=dict(probe=0,proof=0,train=0,cache=0,skip=0,false=0,condition=0,duplicates=0,seen=0,reject=0,guard_blocked=0)
    audit_skips=[]
    domain=DOM[M];wide=DOM[4]; n=len(domain)
    idx=((domain[:,0]+4)*45+(domain[:,1]+2)*9+domain[:,2]+4)
    pts=np.array([((g+4)*45+(m+2)*9+w+4) for g in sorted({-M,0,M}) for m,w in [(-2,-4),(0,0),(2,4)]])
    def f(x):return T[x].reshape(-1,2)
    def learn(A,B,eq,wit):
        pos,neg=store.get(keys(A,B),(0,()))
        if eq:pos=max(pos,M)
        elif wit not in neg:neg=(*neg,wit)
        store[keys(A,B)]=(pos,neg)
    def compare(A,B):
        nonlocal rem
        pos,neg=store.get(keys(A,B),(0,())) if mode in ('carry','wipe') else (0,())
        if pos>=M:
            counters['cache']+=1;return True
        if any(abs(wide[v,0])<=M for v in neg):
            counters['cache']+=1;return False
        if mode!='exact':
            if rem-2*len(pts)<144:return None
            rem-=2*len(pts);counters['probe']+=2*len(pts)
            if np.any(f(A)[pts]!=f(B)[pts]):return False
        if rem-2*n<144:return None
        rem-=2*n;counters['proof']+=2*n
        dif=np.flatnonzero(np.any(f(A)[idx]!=f(B)[idx],axis=1))
        if mode in ('carry','wipe'):learn(A,B,len(dif)==0,int(idx[dif[0]]) if len(dif) else -1)
        return len(dif)==0
    best=p; bestscore=float('inf')
    for rule in [p,*cand]:
        if rem<144:break
        counters['seen']+=1
        if rule in history:
            counters['duplicates']+=1
            if mode!='raw':continue
        if mode in ('fixed','wipe','carry','exact'):
            dup=False
            for prior in ordered:
                match=compare(rule,prior)
                # On insufficient certification budget keep candidate, never merge it.
                if match is None:counters['guard_blocked']+=1;break
                if match:
                    dup=True;counters['skip']+=1
                    audit_skips.append((rule,prior))
                    break
            if dup:continue
        rem-=144;counters['train']+=144
        score=fit(T[rule],valid,M)
        if score<bestscore-1e-10:best=rule;bestscore=score
        else:counters['reject']+=1
        history[rule]=1;ordered.append(rule)
    for A,B in audit_skips:
        assert A!=B
        counters['false']+=int(np.any(f(A)[idx]!=f(B)[idx]))
        counters['condition']+=int(np.any(f(A)!=f(B)))
    assert rem>=0 and counters['probe']+counters['proof']+counters['train']==total-rem
    return best,counters
def run(seed,audit):
    carry={};out=[]
    for e in range(24 if audit else 12):
        r=rng(seed,e,88);p=PARENTS[int(r.integers(len(PARENTS)))];M=(1,2,4)[(e+int(r.integers(2)))%3]
        c=proposals(p,seed,e)
        T={a:table(a) for a in set([p,*c])}
        val,te=fixture(seed,e,6,audit,M),fixture(seed,e,7,audit,M)
        res={}
        for arm in MODES:
            win,count=search(arm,p,c,M,val,carry if arm=='carry' else {},T)
            res[arm]=dict(win=win,cnt=count,test=fit(T[win],te,M))
        parent=fit(T[p],te,M)
        if not audit:
            shadow=min(fit(T[a],te,M) for a in T)
            ref=res['fixed']['test']
        else:shadow=None;ref=None
        out.append(dict(M=M,parent=parent,shadow=shadow,ref=ref,res=res,distinct=len(T),sized=len(carry)))
    return dict(seed=seed,modes=MODES,rows=out)
def verify(root):
    # T30-style sanity fixture: two nested clamps can agree on one domain but not the broader domain.
    a,b=(0,0,0,1),(0,0,1,4)
    assert np.array_equal(trans(a,DOM[1]),trans(b,DOM[1]))
    assert np.any(trans(a,DOM[4])!=trans(b,DOM[4]))
    assert np.any(trans((0,0,0,1),DOM[4])[:,1]!=trans((0,0,1,1),DOM[4])[:,1])
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            z=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(z)).encode()+b'\0'+z).hexdigest()==h
if __name__=='__main__':
    verify(Path(sys.argv[1])); phase=sys.argv[2]
    for s in map(int,sys.argv[4:]):
        assert s in (range(1021,1027) if phase=='audit' else range(1017,1020))
        with (Path(sys.argv[3])/f'{s}.json').open('x') as f:json.dump(run(s,phase=='audit'),f,sort_keys=True,separators=(',',':'))
