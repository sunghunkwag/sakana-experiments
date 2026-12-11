import itertools,sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from t21 import train,fixture,rng
DEV=(((0,0,0,5,0),(1,0,1,5,0)),((2,0,2,0,2),(3,1,2,5,1)),((0,3,3,2,0),(2,0,3,1,3)))
AUD=(((0,2,0,1,0),(2,0,1,0,1)),((0,0,2,1,2),(3,2,2,0,2)),((2,3,3,2,3),(3,0,3,3,1)))
MODES=('paired_carry','paired_wipe','absolute_carry','context_frozen')
PAIRS=list(itertools.combinations(range(4),2))
def edit(p,k,g,seen):
    def replace(ix,val):
        q=list(p)
        for j,x in zip(ix,val):q[j]=x
        return tuple(q)
    if k==0:menu={replace([j],[v]) for j in range(2,5) for v in range(6)}
    if k==1:menu={replace([j],[v]) for j in range(2) for v in range(4)}
    if k==2:menu={replace([a,b],[p[b],p[a]]) for a,b in itertools.combinations(range(2,5),2)}
    if k==3:menu={replace([0,2,3],[a,b,c]) for a,b,c in itertools.product(range(4),range(6),range(6)) if sum([a!=p[0],b!=p[2],c!=p[3]])>=2}
    choices=sorted(menu-seen-{p})
    assert choices
    return choices[int(g.integers(len(choices)))]
def tables(seed,stage,num):
    rows=[]
    for i in range(num):
        c=i%3; idx=i+stage*100
        g=rng(seed,idx,55)
        p=(AUD if stage==1 else DEV)[c][int(g.integers(2))]
        f=fixture(seed,idx,9 if stage==1 else 0)
        items=[]
        for k in range(4):items.append(edit(p,k,rng(seed,idx,k+300),set(items)))
        assert len(set([p,*items]))==5
        R=[train(r,f)[:2] for r in [p,*items]]
        val,test=np.array(R).T
        rows.append(dict(ctx=c,p=p,edit=items,val=((val[0]-val)/val[0]).tolist(),test=((test[0]-test)/test[0]).tolist()))
    return rows
def pick(r,p):
    i=max([0,*(j+1 for j in p)],key=lambda j:r['val'][j])
    return i if r['val'][i]>.005 else 0
def run(seed,pilot):
    dev=tables(seed,0,24);eva=tables(seed,2 if pilot else 1,24 if pilot else 36);trace=[]
    state={};frozen={}
    for c in range(3):
        rows=[r for r in dev if r['ctx']==c]
        a=np.array([r['val'][1:] for r in rows]).mean(0).clip(-.7,.7)
        frozen[c]=max(PAIRS,key=lambda p:sum(r['test'][pick(r,p)] for r in rows))
        state[c]=dict(prior=a,cv=(a[:,None]-a[None,:])*3,nn=np.full((4,4),3.),ad=a*3,an=np.full(4,3.))
    for r in eva:
        c=r['ctx']; S=state[c]; a=S['prior']; x=dict(r,arms={})
        x['oracle']=max(r['test'][pick(r,p)] for p in PAIRS)
        for m in MODES:
            if m=='context_frozen':pair=frozen[c]
            elif m=='absolute_carry':
                q=S['ad']/S['an']+.06/np.sqrt(S['an']);pair=tuple(sorted(np.argsort(-q,kind='stable')[:2].tolist()))
            else:
                s,n=(S['cv'],S['nn']) if m=='paired_carry' else ((a[:,None]-a[None,:])*3,np.full((4,4),3.))
                q=(s/n).mean(1)+.06/np.sqrt(n.mean(1));pair=tuple(sorted(np.argsort(-q,kind='stable')[:2].tolist()))
            j,k=pair
            i=pick(r,pair);v=[r['val'][t+1] for t in pair]
            if m=='paired_carry':
                z=float(np.clip(v[0]-v[1],-.7,.7))
                S['cv'][j,k]+=z;S['cv'][k,j]-=z
                S['nn'][j,k]+=1;S['nn'][k,j]+=1
            if m=='absolute_carry':
                for j,w in zip(pair,v):S['ad'][j]+=float(np.clip(w,-.7,.7));S['an'][j]+=1
            x['arms'][m]=dict(pair=pair,selected=i,gain=r['test'][i],fit=3,failed=sum(w<=.005 for w in v))
        trace.append(x)
    return dict(seed=seed,pilot=pilot,dev=dev,trace=trace,frozen=frozen)
if __name__=='__main__':
    rr=Path(sys.argv[2])
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=rr/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        for f,h in v['blobs'].items():
            x=(d/f).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(x)).encode()+b'\x00'+x).hexdigest()==h
    p='--pilot' in sys.argv
    if not p: assert json.loads(Path('pilot_summary.json').read_text())['headroom']>=2
    with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
