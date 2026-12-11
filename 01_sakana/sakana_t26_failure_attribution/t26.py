import sys,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
from t21 import rng,fixture,train
DEV=((0,0,0,5,0),(0,1,0,5,1),(2,0,1,5,0))
AUD=((0,0,0,5,1),(2,0,0,1,5),(0,2,0,0,1))
M=('split','all','valid','wipe','fixed')
S=5
PAIRS=list(itertools.combinations(range(S),2))
def mutate(p,j,g):
 b=list(p)
 if j==0:b[int(g.integers(2,5))]=int(g.choice([0,1,2]))
 if j==1:b[0]=int(g.integers(4));b[2]=2;b[3]=int(g.integers(4))
 if j==2:b[1]=int(g.choice([0,2,3]));b[4]=2
 if j==3:b[int(g.integers(0,2))]=int(g.integers(4));b[2]=int(g.integers(6));b[4]=int(g.integers(6))
 if j==4:b[0],b[1],b[2],b[3]=2,2,2,int(g.integers(4))
 if b==list(p):b[4]=(b[4]+1)%6
 if g.random()<[.00,.19,.07,.38,.44][j]:b[0]=8
 return b
def table(s,split,n):
 rows=[]
 for i in range(n):
    q=i+split*131;c=i%3;p=(AUD if split==1 else DEV)[c]
    F=fixture(s,q,9 if split==1 else 0)
    x=train(p,F)
    z=[]
    for j in range(S):
        rule=mutate(p,j,rng(s,q,928,j));ok=max(rule[:2])<4
        V=train(rule,F) if ok else None
        val=100*(x[0]-V[0])/x[0] if ok else None
        test=100*(x[1]-V[1])/x[1] if ok else None
        # Committed RNG stream, unrelated to AST and not exposed before a proposal.
        outage=i%7==6 or rng(s,q,317,j).random()<.23
        z.append(dict(rule=rule,ok=ok,validation=val,test=test,outage=outage))
    rows.append(dict(ctx=c,candidates=z,forced=i%7==6))
 return rows
def check(row,p,outage):
    A=[]
    for j in p:
        z=row['candidates'][j]
        st='outage' if outage and z['outage'] else 'invalid' if not z['ok'] else 'valid'
        A.append((j,st,z['validation'] if st=='valid' else None))
    cur=[(j,u) for j,st,u in A if st=='valid' and u>.5]
    chosen=max(cur,key=lambda x:x[1])[0] if cur else None
    return A,chosen,0. if chosen is None else row['candidates'][chosen]['test']
def run(s,p):
 d=table(s,0,24); e=table(s,2 if p else 1,24 if p else 42)
 views={}
 for outage in (False,True):
    prior={};frozen={}
    for c in range(3):
        D=[r for r in d if r['ctx']==c];fixed=max(PAIRS,key=lambda p:sum(check(r,p,outage)[2] for r in D));frozen[c]=fixed
        m=[[] for j in range(S)]
        for r in D:
            A,_,_=check(r,range(S),outage)
            for j,k,v in A:
                if k!='outage':m[j].append(float(np.clip(v,-40,40)) if k=='valid' else -15.)
        prior[c]=np.array([np.mean(v) if v else 0. for v in m])
    init=lambda c:[prior[c].copy()*3,np.full(S,3.),np.full(S,3.)]
    mem={m:{c:init(c) for c in prior} for m in ('split','all','valid')}
    rows=[]
    for r in e:
        c=r['ctx'];row=dict(forced=r['forced'],oracle=max(check(r,p,outage)[2] for p in PAIRS),arms={})
        for m in M:
            if m=='fixed':P=frozen[c]
            else:
                z,n,a=mem[m][c] if m in mem else init(c)
                P=tuple(sorted(np.argsort(-(z/n+8/np.sqrt(a)),kind='stable')[:2].tolist()))
            obs,sel,gain=check(r,P,outage)
            if m in mem:
                for j,typ,v in obs:
                    a[j]+=1
                    if typ=='valid':z[j]+=np.clip(v,-40,40);n[j]+=1
                    elif (m=='split' and typ=='invalid') or m=='all':z[j]-=15.;n[j]+=1
            row['arms'][m]=dict(pair=P,selected=sel,gain=gain,attempts=2,fits=1+sum(st=='valid' for _,st,_ in obs),outage=sum(st=='outage' for _,st,_ in obs),invalid=sum(st=='invalid' for _,st,_ in obs),poor=sum(st=='valid' and v<=.5 for _,st,v in obs))
        if not outage:assert row['arms']['split']==row['arms']['all']
        rows.append(row)
    views['interrupted' if outage else 'clean']=rows
 return dict(seed=s,pilot=p,trace=views,development=d,audit=e)
if __name__=='__main__':
 root=Path(sys.argv[2]);p='--pilot' in sys.argv
 if not p:assert json.loads(Path('pilot_summary.json').read_text())['interrupted']['headroom']>=2
 for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
    d=root/k;assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
    for f,h in v['blobs'].items():
        b=(d/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()==h
 with Path(sys.argv[3]).open('x') as f:json.dump(run(int(sys.argv[1]),p),f,separators=(',',':'))
