import sys, json, hashlib, subprocess
from pathlib import Path
import numpy as np
PARITY=np.array([k.bit_count()%2 for k in range(64)])
ALL=np.arange(64)
PARENT=21
ARMS=('carry','wipe','lineage','uniform','menu','fixed','exhaustive','memoryless','oracle','swapped')
def rng(seed,*tag):
    return np.random.default_rng(np.random.SeedSequence([seed,*tag]))
def hidden(seed,e,dev=False):
    r=rng(seed,e,10)
    # chronologically changing mixture, includes retained and episodic write dependencies
    pool=[(21,17,5,16,63,9),(21,22,37,41,63,42),(21,20,53,55,2,63)]
    if dev: pool=[(21,5,17,16,42,63),(21,22,38,43,63,42),(21,20,23,55,1,63)]
    group=(e//12+int(r.random()<.25))%3
    return int(r.choice(pool[group],p=[.19,.22,.22,.15,.13,.09]))
def create(seed,e,role,target):
    r=rng(seed,e,role)
    n={20:88,21:72,22:128}[role]
    a=r.integers(0,2,(n,6))
    if role==22:
        # audit correlates a randomly selected distractor with another history field
        free=[i for i in range(6) if not (target>>i)&1]
        if free:
            j=free[-1]; k=(j+3)%6
            a[:,j]=a[:,k]^(r.random(n)<.18)
    h=(a@(1<<np.arange(6))).astype(int)
    q=r.integers(0,2,n)
    dummy=r.integers(0,3,n)
    if role==22:
        bits=np.array([1<<i for i in range(6) if target&(1<<i)])
        mate=h^r.choice(bits,n)
        h=np.r_[h,mate];q=np.r_[q,q];dummy=np.r_[dummy,dummy]
        assert np.array_equal(q[:n],q[n:]) and np.array_equal(dummy[:n],dummy[n:])
    y=q^PARITY[h&target]
    if role!=22: y=y^(r.random(n)<({20:.10,21:.06}[role]))
    else: assert np.array_equal(y[:n],1-y[n:]) and np.all(h[:n]!=h[n:])
    return h,q,y
def counts(c,d):
    h,q,y=d
    return ((PARITY[np.asarray(c)[...,None]&h]^q)==y).sum(axis=-1)
def edits(p,t,r):
    z=[(p>>(2*i))&3 for i in range(3)]
    if t==0:
        i=int(r.integers(3));z[i]^=int(r.integers(1,4))
    elif t==1:
        i,j=r.choice(3,2,replace=False);z[i],z[j]=z[j],z[i]
    elif t==2:
        v=int(r.integers(1,4));z=[x^v for x in z]
    else: z=r.integers(4,size=3)
    return int(sum(v<<(2*i) for i,v in enumerate(z)))
def menu_dev():
    weights=np.zeros(64)
    for seed in (987,988,989):
        for e in range(36):
            d=create(seed,e,20,hidden(seed,e,True))
            weights+=counts(ALL,d)
    return np.argsort(-weights,kind='stable')[:8].tolist()
def episode(seed,e,p,score,num,dev,guard,audit,opmode):
    c=[p];typ=[]
    if opmode=='menu':
        for v in MENU:
            if v not in c and len(c)<8: c.append(v)
    else:
        wr=score/num+.12/np.sqrt(num)
        prob=np.exp(9*(wr-wr.max()));prob/=prob.sum()
        for j in range(7):
            t=int(rng(seed,e,j,31).choice(4,p=prob)) if opmode!='uniform' else int(rng(seed,e,j,31).integers(4))
            typ.append(t);c.append(edits(p,t,rng(seed,e,j,32)))
    assert len(c)==8
    pred=counts(c,dev);j=int(np.argmax(pred))
    go=counts([p,c[j]],guard)
    ok=j>0 and go[1]>=go[0]+2
    chosen=c[j] if ok else p
    val=int(counts(chosen,audit))
    gain=(pred[1:]-pred[0])/len(dev[0])
    return dict(p=p,c=c,edits=typ,choice=chosen,ok=bool(ok),trial=pred.tolist(),guard=go.tolist(),counts=val,
                unique=len(set(c)),gain=gain.tolist())
def run(seed):
    states={a:[PARENT,np.zeros(4),np.ones(4)*2] for a in ARMS[:5]}
    trace=[]
    for e in range(36):
        target=hidden(seed,e);dev,guard,audit=[create(seed,e,k,target) for k in (20,21,22)]
        h,q,y=audit
        row={'target':target,'arms':{}}
        for arm in ARMS[:5]:
            parent,s,n=states[arm]
            if arm=='wipe':
                # same nonzero speed prior for both editors; reset learned feedback each task
                s[:]=0;n[:]=2
            rec=episode(seed,e,parent,s,n,dev,guard,audit,arm)
            row['arms'][arm]=rec
            if arm in ('carry','lineage'):
                for t,g in zip(rec['edits'],rec['gain']):
                    s[t]+=g;n[t]+=1
            if arm=='lineage':states[arm][0]=rec['choice']
        ex=int(np.argmax(counts(ALL,dev))); go=counts([PARENT,ex],guard); ex=ex if go[1]>=go[0]+2 else PARENT
        c=row['arms']['carry']['choice']; m=PARITY[h&c]
        row['static']=list(map(int,[counts(63,audit),counts(ex,audit),counts(0,audit),counts(target,audit),
                                     ((np.roll(m,len(m)//2)^q)==y).sum()]))
        trace.append(row)
    return {'seed':seed,'names':ARMS,'menu':MENU,'trace':trace}
def verify(root):
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        p=root/k
        assert subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,sha in v['blobs'].items():
            b=(p/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==sha
if __name__=='__main__':
    verify(Path(sys.argv[1]));MENU=menu_dev()
    for seed in map(int,sys.argv[3:]):
        assert 991<=seed<=996
        with (Path(sys.argv[2])/f'{seed}.json').open('x') as f:
            json.dump(run(seed),f,sort_keys=True,separators=(',',':'))
