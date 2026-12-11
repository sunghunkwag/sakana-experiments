import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
K=6;N=68; EXTRA=84
RULE=((0,0,0,0),(0,0,0,1),(1,1,12,0),(1,0,20,0),
      (2,0,5,0),(2,1,9,0),(2,1,17,0),(2,0,17,1),(2,1,17,1),(1,1,22,1))
ARMS=('carry','wipe','uniform','fixed','norepair','append','conservative','oracle')
def rng(s,*t):return np.random.default_rng(np.random.SeedSequence([s,*t]))
def fixture(seed,e,tag,audit):
    a=rng(seed,e,2);r=rng(seed,e,tag);q=int(a.integers(3));phase=e//8 if audit else 0
    u=a.normal(0,.60,K);v=u.copy()
    if phase==2:v=np.roll(u,1)*.85+.15*u
    x=r.normal(size=(N,K));xt=r.normal(size=(100,K))
    if audit:
        x=.82*x+.38*np.roll(x,1+q,axis=1);xt=.82*xt+.38*np.roll(xt,1+q,axis=1)
    true=(x@u);true[36:]=(x@v)[36:]
    truth=true+r.normal(0,.12,N);dest=xt@v+r.normal(0,.12,len(xt))
    conf=r.random(N)>(.37+.07*q)
    bad=r.random(N)<np.where(conf,.13,.40)
    payload=truth.copy();payload[bad]+=r.choice([-1,1],bad.sum())*r.uniform(.9,2.6,bad.sum())
    correction=r.random(N)<np.where(bad,.56,.055+.055*phase)
    times=[[]for _ in range(N)]
    for j in np.flatnonzero(correction):
        d=int(r.integers(2,7+5*q+2*phase));t=j+d
        if t>=N:continue
        trusted=bool(r.random()<(.88 if bad[j] else .22+.08*phase))
        new=truth[j] if bad[j] else truth[j]+r.choice([-1,1])*r.uniform(.5,1.8)
        times[t].append((int(j),float(new),trusted,bool(bad[j])))
    return q,(x,payload,conf,times,xt,dest,truth)
def step(w,m,x,y,weight):
    grad=(float(x@w)-y)*x
    m=.56*m+.44*np.clip(grad,-4,4)*weight
    w=w-.105*m
    return w,m
def execute(z,rule,extra=EXTRA,debug=False):
    x,y,conf,times,xt,dest,oracle=z;y=y.copy()
    w=np.zeros(K);m=w.copy()
    if rule==-1:kind,filt,H,safe=(0,0,0,0);y=oracle.copy()
    else:kind,filt,H,safe=RULE[rule]
    wt=np.where(conf,1.,.40) if safe else np.ones(N)
    states=[];used=applied=badapplied=over=age=replay=copy=0
    for t in range(N):
        for j,n,trust,good in times[t]:
            if kind==0 or (filt and not trust):continue
            if t-j>H:age+=1;continue
            cost=1 if kind==1 else t-j
            if used+cost>extra:over+=1;continue
            applied+=1;badapplied+=not good;used+=cost
            if kind==1:w,m=step(w,m,x[j],n,1.)
            else:
                y[j]=n;wt[j]=1.
                w,m=states[j]
                for z0 in range(j,t):
                    states[z0]=(w,m);copy+=1
                    w,m=step(w,m,x[z0],y[z0],wt[z0]);replay+=1
        if kind==2:states.append((w,m));copy+=1
        w,m=step(w,m,x[t],y[t],wt[t])
        if debug and kind==2:
            a=np.zeros(K);b=a.copy()
            for i in range(t+1):a,b=step(a,b,x[i],y[i],wt[i])
            assert np.array_equal(a,w) and np.array_equal(b,m)
    loss=float(np.mean((xt@w-dest)**2)/(.15+np.mean(dest**2)))
    return dict(loss=loss,extra=used,accepted=applied,bad=badapplied,over=over,age=age,replay=replay,snapshots=copy)
def dev():
    scores=np.zeros((3,len(RULE)))
    for s in (1027,1028,1029):
        for e in range(9):
            q,x=fixture(s,e,30,False)
            for j in range(len(RULE)):scores[q,j]+=execute(x,j)['loss']
    return np.argmin(scores,axis=1).tolist()
def candidates(seed,e,p,score,num):
    possible=np.array([j for j in range(len(RULE)) if j!=p])
    h=score[possible]/num[possible]+.18/np.sqrt(num[possible])
    prob=np.exp(6*(h-h.max()))
    g=rng(seed,e,65); rank=np.argsort(-(np.log(prob)+g.gumbel(size=len(h))))
    return [p,*[int(j) for j in possible[rank[:4]]]]
def run(seed,fixed):
    s=np.zeros((3,len(RULE)));n=np.ones_like(s)*2
    out=[]
    for e in range(24):
        q,z=fixture(seed,e,15,True);qt,a=fixture(seed,e,16,True);assert q==qt
        row={}
        for arm in ARMS:
            p=fixed[q];V=[]
            if arm in ('carry','wipe','uniform'):
                zero=np.zeros(len(RULE));two=np.ones_like(zero)*2
                c=candidates(seed,e,p,s[q] if arm=='carry' else zero,n[q] if arm=='carry' else two)
                if arm=='uniform':c=[p,*[j for j in ([(e+k)%len(RULE) for k in range(len(RULE))]) if j!=p][:4]]
                V=[execute(z,j) for j in c];p=c[int(np.argmin([v['loss'] for v in V]))]
                if arm=='carry':
                    for j,v in zip(c[1:],V[1:]):
                        s[q,j]+=float(np.clip((V[0]['loss']-v['loss'])/(.10+V[0]['loss']),-.8,.8));n[q,j]+=1
            else:
                if arm!='fixed':p=dict(norepair=0,append=2,conservative=1,oracle=-1)[arm]
                c=[]
            row[arm]={'chosen':p,'candidates':c,'val':V,'test':execute(a,p)}
        out.append({'q':q,'arm':row})
    return dict(seed=seed,names=ARMS,fixed=fixed,trace=out)
def verify(root):
    execute(fixture(1023,0,11,False)[1],8,debug=True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=root/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            b=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
if __name__=='__main__':
    verify(Path(sys.argv[1]));F=dev()
    for s in map(int,sys.argv[3:]):
        assert 1031<=s<=1036
        with (Path(sys.argv[2])/f'{s}.json').open('x') as f:json.dump(run(s,F),f,sort_keys=True,separators=(',',':'))
