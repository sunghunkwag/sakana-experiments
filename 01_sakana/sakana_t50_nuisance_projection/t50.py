import argparse,json,itertools
from pathlib import Path
import numpy as np
D=8;n=24;ch='ABab'; I=np.eye(D)
rules=['I',*ch,*[a+b for a,b in itertools.product(ch,repeat=2) if a.upper()!=b.upper()]]
R=len(rules); bases=[0,1,2,3,4]
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def unit(x):return x/max(np.linalg.norm(x),1e-12)
def proj(C):
    s,V=np.linalg.eigh(C)
    k=1+int(s[-2]>.23*s[-1])+int(s[-3]>.29*s[-1])
    W=V[:,-k:]
    return W@W.T,k
def world(seed,g,i):
    r=np.random.default_rng(np.random.SeedSequence([seed,314,g,i]))
    phase=g//6
    q,_=np.linalg.qr(r.normal(size=(D,D)))
    rank=(2,3,2,3)[phase]
    noise=q[:,:rank]
    real=unit(q[:,rank:]@r.normal(size=D-rank))
    shared=unit(noise@r.normal(size=rank))
    ov=(0,.05,.25,.78)[phase]
    y=np.sqrt(1-ov**2)*real+ov*shared
    eps=noise@r.normal(size=rank)*(1.25,1.,1.20,.95)[phase]
    x=y+eps+.17*r.normal(size=D)
    A=q[:,[0,1]] if phase<2 else np.stack([unit(.6*q[:,0]+.8*q[:,4]),q[:,5]],axis=1) if phase==2 else q[:,[0,3,4]]
    B=q[:,[4,5]] if phase==0 else q[:,[1,2]] if phase==1 else q[:,[1,6]] if phase==2 else q[:,[0,5,6]]
    def ref(P):return r.normal(size=(n,P.shape[1]))@P.T+.19*r.normal(size=(n,D))
    U,V=ref(A),ref(B); C=U.T@U/n; E=V.T@V/n
    P,ka=proj(C); Q,kb=proj(E)
    union,ku=proj(C+E)
    s,Z=np.linalg.eigh(P+Q); same=Z[:,s>1.75]; common=same@same.T
    diag=np.linalg.qr(r.normal(size=(D,D)))[0][:,:ka]; rand=diag@diag.T
    maps={'A':I-P,'B':I-Q,'a':I-.5*P,'b':I-.5*Q}
    bank={}
    for k in rules:
        h=x
        if k!='I':
            for a in k:h=maps[a]@h
        bank[k]=h
    bank.update(union=(I-union)@x,common=(I-common)@x,scalar_A=x*np.linalg.norm(bank['A'])/np.linalg.norm(x),random_A=(I-rand)@x, skip=np.zeros(D),known=(I-noise@noise.T)@x)
    b=(0,.15,.35,.60)[phase]
    proxy=y+b*eps+.33*r.normal(size=D)
    # Match effects of all arms under exactly the same x, target and replay.
    true={k:float(np.sum((v-y)**2)) for k,v in bank.items()}
    est={k:float(np.sum((v-proxy)**2)) for k,v in bank.items()}
    return true,est
def edits(parent):
    if parent=='I':return [x for x in rules if len(x)==1 and x!='I']
    return [x for x in rules if x!=parent and (x=='I' or x.startswith(parent) or parent.startswith(x) or (len(parent)==len(x) and sum(a!=b for a,b in zip(x,parent))==1))]
mut=['carry','formula_only','wipe','random']
def seedrun(seed,dev):
    r=np.random.default_rng(np.random.SeedSequence([seed,991]))
    parent={a:'I' for a in mut}
    credit=dict.fromkeys(rules,0.)
    records=[]; propose=[]
    for g in range(24):
      # Frozen random numbers shared by all proposal paths, with channels independent.
      noise=r.uniform(-.06,.06,R); primary=list(np.array(rules)[r.permutation(R)])
      truth,proxy=world(seed,g,0)
      rec=[world(seed,g,i)[0] for i in range(1,8)]
      vv={k:float(np.mean([a[k] for a in rec])) for k in truth}
      selected={}
      for a in mut:
        before=parent[a]
        pool=edits(before)
        if a=='carry': child=max(pool,key=lambda k:credit[k]+noise[rules.index(k)])
        else: child=next(k for k in primary if k in pool)
        names=[before,child,next(k for k in primary if k not in (child,before))]
        if a=='random':names=primary[:3]
        nxt=min(names,key=proxy.get);selected[a]=nxt
        if a in ('carry','formula_only'):parent[a]=nxt
        if a=='carry':
           for k in names: credit[k]=.75*credit[k]+.25*(proxy['I']-proxy[k])
        propose.append([g,a,names,nxt,int(nxt!=before),int(vv[nxt]>=vv[before]),sum(int(vv[k]>=vv[before]) for k in names if k!=before)])
      records.append(dict(g=g,values=vv,selected=selected,adaptive={a:vv[v] for a,v in selected.items()}))
    return dict(seed=seed,records=records,propose=propose)
def summarize(rows, sl, fixed):
    labels=mut+['dev_fixed','I','A','B','AB','BA','union','common','scalar_A','random_A','skip','known']
    return {k:float(np.mean([(x['adaptive'][k] if k in mut else x['values'][fixed if k=='dev_fixed' else k]) for s in rows for x in s['records'][sl]])) for k in labels}
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw');a=p.parse_args()
 path=Path(a.dir);path.mkdir(exist_ok=True)
 if a.mode=='dev':
    d=[seedrun(s,True) for s in [1187,1188,1189]]
    v={k:float(np.mean([z['values'][k] for s in d for z in s['records']])) for k in rules}
    fixed=min(v,key=v.get)
    oracle=float(np.mean([min(z['values'][k] for k in rules) for s in d for z in s['records']]))
    ans=dict(fixed=fixed, fixed_loss=v[fixed],oracle=oracle,headroom=1-oracle/v[fixed],rule_means=v,runs=d)
    dump(path/'dev.json',ans);print({k:ans[k] for k in ('fixed','fixed_loss','oracle','headroom')});return
 dev=json.loads(Path('raw/dev.json').read_text());assert dev['headroom']>=.05
 fixed=dev['fixed'];ss=[1191] if a.mode=='replay' else list(range(1191,1197));rows=[seedrun(s,False) for s in ss]
 for s in rows:dump(path/(str(s['seed'])+'.json'),s)
 if a.mode=='replay':return
 stage=[summarize(rows,slice(i,i+6),fixed) for i in range(0,24,6)]
 gates=['wipe','formula_only','random','dev_fixed']
 late=stage[-1]
 rel={k:1-late['carry']/late[k] for k in gates}
 joint=0;narrowwins=0
 for s in rows:
    l=summarize([s],slice(18,24),fixed)
    joint+=all(l['carry']<l[k] for k in gates)
    f=summarize([s],slice(0,6),fixed)
    narrowwins+=f['A']<min(f['scalar_A'],f['random_A'])
 growth=rel['wipe']-(1-stage[0]['carry']/stage[0]['wipe'])
 dif=np.array([summarize([s],slice(18,24),fixed)['wipe']-summarize([s],slice(18,24),fixed)['carry'] for s in rows])
 ci=np.quantile(np.random.default_rng(11990).choice(dif,(10000,len(dif))).mean(1),[.025,.975]).tolist()
 narrow=all(stage[0]['A']<=.9*stage[0][k] for k in ['scalar_A','random_A']) and narrowwins>=5
 s=dict(by_phase=stage,dev_fixed=fixed,late_relative=rel,joint_wins=joint,growth=growth,carry_minus_wipe_improvement_ci=ci,
        narrow_pass=narrow,narrow_wins=narrowwins,promotion=all(x>=.05 for x in rel.values()) and joint>=5 and growth>=.03,
        worlds=6*24*8,unlabeled_reads=6*24*8*2*n,support_proxy_rule_scores=6*24*4*3,
        replay_values=6*24*7*len(rows[0]['records'][0]['values']),bad_nonparent_candidates={a:int(sum(x[-1] for s in rows for x in s['propose'] if x[1]==a)) for a in mut},
        changed={a:int(sum(x[4] for s in rows for x in s['propose'] if x[1]==a)) for a in mut},numpy=np.__version__)
 dump(path/'summary.json',s); print(json.dumps(s),flush=True)
if __name__=='__main__':main()
