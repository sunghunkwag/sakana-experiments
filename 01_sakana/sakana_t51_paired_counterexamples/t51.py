import json,itertools,sys
from pathlib import Path
import numpy as np
RULE=['skip']+[a+b for a,b in itertools.product('ABSTX','pgd')]
ARMS=['carry','formula','wipe','random']
CTRL=['factual','mismatch','Sp','Tg','skip','oracle']
def dump(path,x):
 Path(path).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def unit(v):return v/np.linalg.norm(v)
def world(seed,g,i):
 r=np.random.default_rng(np.random.SeedSequence([seed,g,i,451]))
 j=g//6
 invalid=j%2; drift=j//2
 y=unit(r.normal(size=6))
 shift=unit(.55*y+r.normal(size=6))
 Ns=r.normal(size=(2,6))*.60
 sig=.13
 plus=y+Ns+r.normal(0,sig,(2,6))
 q=r.random(2)
 bad=(q<(.65 if invalid else 0))
 # Matched meta-data distribution mechanism; factual targets never drift.
 tag=np.clip(np.where(bad,.30,.74)+r.normal(0,.36 if invalid else .20,2),.01,.99)
 gain=r.uniform(.15,.9,2) if drift else np.ones(2)
 minus=y-gain[:,None]*Ns+bad[:,None]*2.4*shift+r.normal(0,sig,(2,6))
 # Use independent worlds as deliberately mismatched counterfactual mates.
 other=unit(r.normal(size=6))
 sham=other-gain[:,None]*r.normal(0,.6,(2,6))+r.normal(0,sig,(2,6))
 mean=(plus+minus)/2
 # A noisy pre-observed calibration, provided for every arm.
 k=np.clip(gain+r.normal(0,.12,2),.15,1.35)
 extrap=np.mean((k[:,None]*plus+minus)/(1+k[:,None]),axis=0)
 disagree=np.linalg.norm(mean[0]-mean[1])
 pred=dict(A=mean[0],B=mean[1],S=mean.mean(0),T=mean[np.argmax(tag)],X=extrap)
 cand={a+b:w*(1 if b=='p' else 0 if (b=='g' and tag.max()<.62) or (b=='d' and disagree>.75) else 1) for a,w in pred.items() for b in 'pgd'}
 cand.update(skip=np.zeros(6),factual=plus.mean(0),mismatch=(plus+sham).mean(0)/2,oracle=mean[~bad].mean(0) if (~bad).any() else np.zeros(6))
 proxy=y+.20*r.normal(size=6)+(.35*shift if bad.any() else 0)
 loss=lambda z:{k:float(np.sum((z-v)**2)) for k,v in cand.items()}
 return loss(y),loss(proxy),int(bad.sum())
def adj(p):
 if p=='skip':return ['Ap','Bp','Sp','Tp','Xp']
 return ['skip']+[k for k in RULE[1:] if sum(a!=b for a,b in zip(k,p))==1]
def trial(s):
 rng=np.random.default_rng(np.random.SeedSequence([s,393]))
 hist=dict.fromkeys(RULE,0.)
 par=dict.fromkeys(ARMS,'Sp')
 out=[]
 for g in range(24):
    _,proxy,_=world(s,g,0)
    data=[world(s,g,j) for j in range(1,8)]
    values={k:float(np.mean([x[0][k] for x in data])) for k in data[0][0]}
    pref=list(rng.permutation(RULE)); jitter=dict(zip(RULE,rng.uniform(-.035,.035,len(RULE))))
    l={}
    for a in ARMS:
       p=par[a]; links=adj(p)
       child=max(links,key=lambda k:hist[k]+jitter[k]) if a=='carry' else next(k for k in pref if k in links)
       cand=[p,child,next(k for k in pref if k!=p and k!=child)] if a!='random' else pref[:3]
       nxt=min(cand,key=proxy.get)
       l[a]=dict(parent=p,candidates=cand,selected=nxt,failed_nonparent=sum(values[k]>=values[p] for k in cand if k!=p))
       if a in ('carry','formula'):par[a]=nxt
       if a=='carry':
           for k in cand:hist[k]=.70*hist[k]+.30*(proxy['Sp']-proxy[k])
    out.append(dict(loss=values,edit=l,invalid_count=int(sum(x[2] for x in data))))
 return out
def mean(data,phase,fixed):
 d=[v for xs in data for v in xs[6*phase:6*phase+6]]
 z={k:float(np.mean([x['loss'][x['edit'][k]['selected']] for x in d])) for k in ARMS}
 z.update({k:float(np.mean([x['loss'][v] for x in d])) for k,v in [(k,k) for k in CTRL]+[('fixed',fixed)]})
 return z
mode=sys.argv[1]; path=Path(sys.argv[2] if len(sys.argv)>2 else 'raw');path.mkdir(exist_ok=True)
if mode=='dev':
 S={str(s):trial(s) for s in range(1197,1200)}
 D=[x for xs in S.values() for x in xs]
 F=min(RULE,key=lambda k:np.mean([x['loss'][k] for x in D]))
 head=1-np.mean([min(x['loss'][k] for k in RULE) for x in D])/np.mean([x['loss'][F] for x in D])
 dump(path/'dev.json',dict(fixed=F,headroom=float(head),raw=S)); print(F,head)
else:
 D=json.loads(Path('raw/dev.json').read_text());assert D['headroom']>=.05
 F=D['fixed']; S={s:trial(s) for s in ([1201] if mode=='replay' else range(1201,1207))}
 for k,v in S.items():dump(path/f'{k}.json',v)
 if mode=='replay':sys.exit()
 m=[mean(S.values(),q,F) for q in range(4)]
 J=['wipe','formula','random','fixed']
 z=[mean([a],3,F) for a in S.values()]
 w=sum(all(u['carry']<u[k] for k in J) for u in z)
 w2=sum(u['Sp']<min(u['factual'],u['mismatch']) for u in [mean([a],0,F) for a in S.values()])
 late={k:1-m[3]['carry']/m[3][k] for k in J}
 growth=late['wipe']-(1-m[0]['carry']/m[0]['wipe'])
 dd=np.array([u['wipe']-u['carry'] for u in z])
 ci=np.quantile(np.random.default_rng(551).choice(dd,(10000,6)).mean(1),[.025,.975]).tolist()
 r=dict(phases=m,late=late,dev_fixed=F,late_wins=w,growth=growth,late_carry_vs_wipe_absolute_ci=ci,
 narrow_wins=w2,narrow=w2>=5 and m[0]['Sp']<=.90*min(m[0]['factual'],m[0]['mismatch']),
 promoted=w>=5 and min(late.values())>=.05 and growth>=.03,worlds=1152,reads=6912,used_proxy_scores=1728,
 actual_values_per_loss_kind=1152*(len(RULE)+3),invalid_counts=[sum(x['invalid_count'] for a in S.values() for x in a[6*k:6*k+6]) for k in range(4)],
 changes=sum(x['edit']['carry']['selected']!=x['edit']['carry']['parent'] for a in S.values() for x in a),
 failed=sum(x['edit']['carry']['failed_nonparent'] for a in S.values() for x in a),numpy=np.__version__)
 dump(path/'summary.json',r);print(json.dumps(r))
