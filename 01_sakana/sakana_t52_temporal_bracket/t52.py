import itertools,json,sys
from pathlib import Path
import numpy as np
R=['skip']+[a+b for a,b in itertools.product('LRCM','0WG')]
A=['carry','formula','wipe','random']
C=['Cn','Ln','Mn','sham','CW','CG','skip','oracle','floor']
def unit(x):return x/np.linalg.norm(x)
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def world(seed,g,j):
 r=np.random.default_rng(np.random.SeedSequence([seed,g,j,52]))
 ph=g//6
 y=unit(r.normal(size=6)); v=unit(r.normal(size=6))
 shock=unit(r.normal(size=6))*[.36,.36,1.10,1.10][ph]
 time=r.uniform(.18,.82)
 N=r.normal(0,.46,6)
 slope=1.7*v
 curve=r.normal(0,[0,.38,.07,.36][ph],6)
 a0=y+N-time*slope+r.normal(0,.10,6)
 a1=y+N+(1-time)*slope+r.normal(0,.10,6)
 b=y-N-4*time*(1-time)*curve+shock+r.normal(0,.10,6)
 sham=y+r.normal(0,.75,6)
 choose={'C':a0*(1-time)+a1*time,'L':a0,'R':a1,'M':(a0+a1)/2}
 real=np.array([y,y+shock])
 E={}; P={}; scores=[]
 fall=[.03,.04,.09,.61][ph]
 for m in range(2):
    truth=real[m]
    law=2*m-1
    bad=r.random()<fall
    # Dropout or sign-aliasing randomly at a preregistered rate.
    val=(law if not bad else (0 if r.random()<.55 else -law))*shock+r.normal(0,[.11,.15,.14,.33][ph],6)
    valcap=val*min(1.,.55/max(np.linalg.norm(val),1e-9))
    alt={}
    for a,f in choose.items():
      base=(b+f)/2
      for c,z in [('0',0),('W',.5*val),('G',.5*valcap)]:
         alt[a+c]=base+z
    alt.update(skip=np.zeros(6),sham=(b+a0*(1-time)+time*sham)/2,oracle=alt['C0']+.5*law*shock)
    proxy=truth+.20*r.normal(size=6)+([.04,.10,.12,.52][ph])*(-law)*shock
    E[m]={k:float(np.sum((truth-vv)**2)) for k,vv in alt.items()}
    P[m]={k:float(np.sum((proxy-vv)**2)) for k,vv in alt.items()}
    scores.append(int(bad))
 blind={k:.5*(E[0][k]+E[1][k]) for k in E[0]}
 floor=float(.25*np.sum(shock**2))
 # Both labels share the same no-witness features; their pair error is bounded.
 assert all(blind[k]>=floor-1e-12 for k in ('L0','R0','C0','M0','sham','skip'))
 return blind,{k:.5*(P[0][k]+P[1][k]) for k in P[0]},floor,sum(scores)
def edits(p):
 if p=='skip':return ['L0','R0','C0','M0']
 return ['skip']+[z for z in R[1:] if sum(a!=b for a,b in zip(z,p))==1]
def run(s):
 rng=np.random.default_rng(np.random.SeedSequence([s,593]))
 par=dict.fromkeys(A,'C0'); credit=dict.fromkeys(R,0.)
 out=[]
 for g in range(24):
  _,proxy,*_=world(s,g,0)
  d=[world(s,g,i) for i in range(1,8)]
  losses={k:float(np.mean([x[0][k] for x in d])) for k in d[0][0]}
  losses['floor']=float(np.mean([x[2] for x in d]))
  order=list(rng.permutation(R)); tie=dict(zip(R,rng.normal(0,.05,len(R))))
  picks={}
  for a in A:
    p=par[a]; pool=edits(p)
    child=max(pool,key=lambda z:credit[z]+tie[z]) if a=='carry' else next(z for z in order if z in pool)
    cand=order[:3] if a=='random' else [p,child,next(z for z in order if z!=p and z!=child)]
    win=min(cand,key=proxy.get)
    if a in ('carry','formula'):par[a]=win
    if a=='carry':
        for k in cand:credit[k]=.75*credit[k]+.25*(proxy['C0']-proxy[k])
    picks[a]=[p,cand,win,sum(losses[k]>=losses[p] for k in cand if k!=p)]
  out.append(dict(loss=losses,picks=picks,bad_witness=sum(x[3] for x in d)))
 return out
def means(S,ph,F):
 corp=[z for run in S for z in run[ph*6:ph*6+6]]
 ctrl={k:k for k in ['C0','L0','M0','sham','CW','CG','skip','oracle','floor']}
 ctrl['devfixed']=F
 z={k:float(np.mean([x['loss'][r] for x in corp])) for k,r in ctrl.items()}
 z.update({k:float(np.mean([x['loss'][x['picks'][k][2]] for x in corp])) for k in A})
 return z
mode=sys.argv[1]; folder=Path(sys.argv[2] if len(sys.argv)>2 else 'raw');folder.mkdir(exist_ok=True)
if mode=='dev':
 D=[run(s) for s in range(1207,1210)]; cases=[v for row in D for v in row]
 F=min(R,key=lambda k:np.mean([x['loss'][k] for x in cases]))
 H=1-np.mean([min(x['loss'][k] for k in R) for x in cases])/np.mean([x['loss'][F] for x in cases])
 dump(folder/'dev.json',dict(fixed=F,headroom=float(H),raw=D));print(F,H)
else:
 D=json.loads(Path('raw/dev.json').read_text());assert D['headroom']>=.05
 F=D['fixed']; S={s:run(s) for s in ([1211] if mode=='replay' else range(1211,1217))}
 for s,x in S.items():dump(folder/f'{s}.json',x)
 if mode=='replay':sys.exit()
 p=[means(S.values(),i,F) for i in range(4)]
 B=['formula','wipe','random','devfixed']; late={k:1-p[-1]['carry']/p[-1][k] for k in B}
 per=[means([x],3,F) for x in S.values()]
 joint=sum(all(z['carry']<z[k] for k in B) for z in per)
 improve=late['wipe']-(1-p[0]['carry']/p[0]['wipe'])
 nd=sum(z['C0']<min(z['L0'],z['sham']) for z in [means([x],0,F) for x in S.values()])
 d=np.array([z['wipe']-z['carry'] for z in per])
 ci=np.quantile(np.random.default_rng(5212).choice(d,(10000,len(d))).mean(1),[.025,.975]).tolist()
 out=dict(phases=p,late=late,joint=joint,growth=improve,carry_wipe_abs_ci=ci,narrow=nd>=5 and p[0]['C0']<=.9*min(p[0]['L0'],p[0]['sham']),narrow_wins=nd,
 promoted=min(late.values())>=.05 and joint>=5 and improve>=.03,edits=sum(z['picks']['carry'][0]!=z['picks']['carry'][2] for x in S.values() for z in x),
 bad_proposals=sum(z['picks']['carry'][3] for x in S.values() for z in x),
 witness_failures=[sum(z['bad_witness'] for x in S.values() for z in x[i*6:i*6+6]) for i in range(4)],
 paired_worlds=1152,individual_cases=2304,nominal_vector_reads=11520,used_candidate_scores=1728,actual_computed_scores_per_loss_kind=2304*(len(R)+2),numpy=np.__version__)
 dump(folder/'summary.json',out);print(json.dumps(out))
