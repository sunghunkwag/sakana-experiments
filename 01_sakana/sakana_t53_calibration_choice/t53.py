import numpy as np,sys,json,itertools
from pathlib import Path
R=['skip']+[i+j for i,j in itertools.product('NSRC','dbg')]
A=['carry','formula','wipe','random']
C=['Nd','Sd','Rd','Cd','skip','anchor','unadjusted','faithful_sign','faithful_cue','oracle']
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def world(s,g,i):
 a=np.random.default_rng(np.random.SeedSequence([s,g,i,53])); stage=g//6
 y=a.choice([-1,1])*a.uniform(.5,1.5)
 sign=1 if stage==0 else -1 if stage==1 else a.choice([-1,1])
 bias=a.choice([-1,1])*a.uniform(.72,1.17) if sign==1 else a.uniform(-.16,.16)
 mode=(sign<0) != (a.random()<[.08,.08,.17,.29][stage])
 x=sign*y+bias+a.normal(0,.22); an=y+a.normal(0,.64)
 repeat=sign*y+bias+a.normal(0,.22)
 e0,e1=a.normal(0,.16,2)
 n=bias+e0; z=sign+bias+e1
 hc=a.random()<(.78 if stage==3 else 0)
 # Identical latent data; alter only the calibration channel.
 n_obs=-bias+e0 if hc else n
 z_obs=-sign-bias+e1 if hc else z
 def signed(e):return 1 if e>=0 else -1
 def after(v):return signed(v)*x
 vals={'N':x-n_obs,'S':after(z_obs),'R':(x+repeat)/2}
 vals['C']=vals['S' if mode else 'N']
 est={k+c:(v if c=='d' else .5*(v+an) if c=='b' else an if abs(v-an)>1 else v) for k,v in vals.items() for c in 'dbg'}
 est.update(skip=0.,anchor=an,unadjusted=x,faithful_sign=after(z),faithful_cue=after(z) if mode else x-n,oracle=sign*(x-bias))
 q=y+a.normal(0,.34)+(.30*(x-y) if stage==3 else 0)
 return {k:float((v-y)**2) for k,v in est.items()},{k:float((v-q)**2) for k,v in est.items()},int(hc)
def adj(p):
 if p=='skip':return ['Nd','Sd','Rd','Cd']
 return ['skip']+[k for k in R[1:] if sum(a!=b for a,b in zip(k,p))==1]
def run(s):
 rng=np.random.default_rng(np.random.SeedSequence([s,537]))
 par=dict.fromkeys(A,'Cb'); credit=dict.fromkeys(R,0.)
 out=[]
 for g in range(24):
  _,q,_=world(s,g,0)
  ds=[world(s,g,i) for i in range(1,8)]
  avg={k:float(np.mean([x[0][k] for x in ds])) for k in ds[0][0]}
  rr=list(rng.permutation(R)); j=dict(zip(R,rng.uniform(-.08,.08,len(R))))
  picks={}
  for k in A:
    p=par[k]; ls=adj(p)
    c=max(ls,key=lambda z:credit[z]+j[z]) if k=='carry' else next(z for z in rr if z in ls)
    cand=rr[:3] if k=='random' else [p,c,next(z for z in rr if z!=p and z!=c)]
    best=min(cand,key=q.get)
    if k in ('carry','formula'):par[k]=best
    if k=='carry':
      for z in cand:credit[z]=.73*credit[z]+.27*(q['Cb']-q[z])
    picks[k]=[p,cand,best,sum(avg[z]>=avg[p] for z in cand if z!=p)]
  out.append(dict(loss=avg,pick=picks,mismatch=sum(x[2] for x in ds)))
 return out
def mean(rows,i,f):
 z=[b for a in rows for b in a[i*6:i*6+6]]
 return {**{k:float(np.mean([x['loss'][x['pick'][k][2]] for x in z])) for k in A},**{k:float(np.mean([x['loss'][k] for x in z])) for k in C},'fixed':float(np.mean([x['loss'][f] for x in z]))}
m=sys.argv[1]; d=Path(sys.argv[2] if len(sys.argv)>2 else 'raw');d.mkdir(exist_ok=True)
if m=='dev':
 r=[run(s) for s in range(1217,1220)]; z=[x for y in r for x in y]
 f=min(R,key=lambda k:np.mean([x['loss'][k] for x in z]))
 h=1-np.mean([min(x['loss'][k] for k in R) for x in z])/np.mean([x['loss'][f] for x in z])
 dump(d/'dev.json',dict(fixed=f,headroom=float(h),raw=r));print(f,h)
else:
 p=json.loads(Path('raw/dev.json').read_text());assert p['headroom']>=.05
 f=p['fixed']; rr={s:run(s) for s in ([1221] if m=='replay' else range(1221,1227))}
 for s,b in rr.items():dump(d/(str(s)+'.json'),b)
 if m=='replay':sys.exit()
 phases=[mean(rr.values(),i,f) for i in range(4)]
 pair=[mean([a],3,f) for a in rr.values()]
 ks=['wipe','formula','random','fixed']
 j=sum(all(x['carry']<x[k] for k in ks) for x in pair)
 rel={k:1-phases[-1]['carry']/phases[-1][k] for k in ks}
 growth=rel['wipe']-(1-phases[0]['carry']/phases[0]['wipe'])
 w=sum(x['Sd']<x['Rd'] for x in [mean([a],1,f) for a in rr.values()])
 delta=np.array([x['wipe']-x['carry'] for x in pair])
 out=dict(fixed=f,phases=phases,late=rel,joint=j,growth=growth,
  ci=np.quantile(np.random.default_rng(5319).choice(delta,(10000,6)).mean(1),[.025,.975]).tolist(),
  narrow=w>=5 and phases[1]['Sd']<=.9*phases[1]['Rd'],narrow_wins=w,
  promoted=j>=5 and min(rel.values())>=.05 and growth>=.03,
  edited=sum(x['pick']['carry'][0]!=x['pick']['carry'][2] for a in rr.values() for x in a),
  failed=sum(x['pick']['carry'][3] for a in rr.values() for x in a),
  late_mismatch=sum(x['mismatch'] for a in rr.values() for x in a[18:]),
  worlds=1152,allowed_reads_per_world=3,shadow_values_per_kind=1152*(len(R)+5),used_candidate_scores=1728)
 dump(d/'summary.json',out);print(json.dumps(out))
