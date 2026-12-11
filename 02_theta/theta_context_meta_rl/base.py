import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
from vendor.theta_tokenizer import ThetaTokenizer

torch.set_num_threads(1)
TOK=ThetaTokenizer()
F,A=9,3
LIMIT=20
RANK=6

def features(pos,cue,prev,steps):
    x=(pos-3)/3
    p=np.zeros(3);p[prev]=1
    return np.r_[1., cue, x, x*cue, steps/8, p, abs(x)]
def encode(w):
    t,m,p=TOK.tokenize({'actor.weight':torch.tensor(w,dtype=torch.float32)})
    return t,m,p
def rec(t,m,p):
    ref={'actor.weight':torch.zeros((A,F), dtype=torch.float32)}
    return TOK.detokenize(t,m,p,ref)['actor.weight'].numpy().astype(float)
def soft(x):
    u=np.exp(x-x.max(axis=-1,keepdims=True));return u/u.sum(axis=-1,keepdims=True)
def env(t,shift=False):
    r=np.random.default_rng(t)
    cue=int(r.choice([-1,1]))
    goal=cue if (not shift or r.random()<.45) else -cue
    return cue,goal,float(r.uniform(.00,.30)),int(r.integers(1,6)),float(r.uniform(0,.75)),float(r.uniform(.06,.24))
def roll(w,e,rr,training=True):
    cue,goal,slip,trap,pen,boost=e
    pos=3; prev=1; seq=[]; total=0.
    for j in range(8):
        x=features(pos,cue,prev,j)
        p=soft(w@x); a=int(np.searchsorted(np.cumsum(p),rr[j,0],side='right'))
        prev=min(a,2)
        move=[-1,1,2][prev]
        if rr[j,1]<slip:move=-1 if rr[j,2]<.50 else 1
        nxt=int(np.clip(pos+move,0,6))
        r=-.045-.07*(prev==2)-pen*(nxt==trap)+boost*goal*(nxt-pos)/2
        done=(nxt==(6 if goal==1 else 0))
        if done:r+=2
        total+=r
        if training:
            d=-p;d[prev]+=1;seq.append((d[:,None]*x,r))
        pos=nxt
        if done: break
    if not training:return float(total)
    g=np.zeros_like(w);G=0.
    for d,r in reversed(seq):
        G=r+.92*G; g+=d*(G-.25)
    return float(total),g/len(seq)

def streams(seed,tid,stage,n):
    return np.random.default_rng(np.random.SeedSequence([seed,tid,stage])).random((n,8,3))
def test(w,e,seed,tid,k):
    return float(np.mean([roll(w,e,rr,False) for rr in streams(seed,tid,k,16)]))
def fit_source(seed):
    models=[];deltas=[]
    for tid in range(101,117):
        e=env(tid);w=np.zeros((A,F))
        for i,rr in enumerate(streams(seed,tid,1,65)):
            ret,g=roll(w,e,rr)
            w+=.22*np.clip(g,-2,2)
            if (i+1)%13==0:deltas.append(w.copy())
        models.append(w.copy())
    t,mask,p=encode(models[0])
    check=rec(t,mask,p)
    assert t.shape==(3,256) and int(mask.sum())==A*F and np.max(np.abs(check-models[0]))<1e-6
    zs=np.stack([encode(x)[0].numpy()[mask.numpy()] for x in deltas])
    _,_,vt=np.linalg.svd(zs-zs.mean(0),full_matrices=False)
    assert np.allclose(vt[:RANK]@vt[:RANK].T,np.eye(RANK),atol=1e-5)
    return rec(*encode(np.stack(models).mean(0))),vt[:RANK].astype(float)

def apply(w,g,a,V,memory,xs):
    if a==1:
        v=g.reshape(-1);g=(V.T@(V@v)).reshape(A,F)
    if a==2 and memory:
        p=soft(xs@w.T)
        tgt=np.stack([m[1] for m in memory]).mean(0)
        g=g+.42*(tgt-p).T@xs/len(xs)
    return np.clip(w+.24*np.clip(g,-2,2),-8,8)

def qstate(j,cue,last):
    return (int(j>=5)+int(j>=11)+int(j>=17),int(cue>0),int(last>=0.)+int(last>=1.))
def bank(w,e):
    cue=e[0]
    x=np.array([features(p,cue,i,s) for p in range(7) for i in range(3) for s in (0,3,6)])
    return x,soft(x@w.T)
def bank_data(mem):
    if not mem:return None,None
    # Distill one saved policy per cue on its exact stored inputs; old weights never load as a running policy.
    X=np.concatenate([m[0] for m in mem]); y=np.concatenate([m[1] for m in mem])
    return X,[(None,y)]

def train_q(seed,w0,V):
    Q=np.zeros((4,2,3,3));r=np.random.default_rng(seed+791)
    w=w0.copy(); memory=[]
    for cycle in range(3):
      for tid in range(201,225):
        e=env(tid,shift=(tid%4==0));xs,mm=bank_data(memory);last=0.
        for j,rr in enumerate(streams(seed,tid,8+cycle,LIMIT)):
            s=qstate(j,e[0],last)
            a=int(r.integers(3)) if r.random()<.28 else int(np.argmax(Q[s]))
            ret,g=roll(w,e,rr)
            w=apply(w,g,a,V,mm,xs)
            sp=qstate(j+1,e[0],ret)
            Q[s+(a,)]+=.12*(ret+.82*(np.max(Q[sp]) if j<LIMIT-1 else 0)-Q[s+(a,)])
            last=ret
        memory=(memory+[bank(w,e)])[-8:]
    return Q

def evaluate(seed,tids,w0,V,Q,kind):
    w=w0.copy() if kind!='scratch' else np.zeros_like(w0)
    memory=[]; rows=[]; envs=[]; initial=[]
    for i,tid in enumerate(tids):
        e=env(tid,shift=(i>=len(tids)-len(tids)//3))
        before=test(w,e,seed,tid,61)
        xs,mm=bank_data(memory); last=0.; acts=[]; partial=None
        action_rng=np.random.default_rng(np.random.SeedSequence([seed,tid,91]))
        for j,rr in enumerate(streams(seed,tid,55,LIMIT)):
            if kind in ('meta','state_shuffle'):
                stage,cue,ret=qstate(j,e[0],last)
                if kind=='state_shuffle': cue=1-cue; ret=(ret+1)%3
                a=int(np.argmax(Q[stage,cue,ret]))
            elif kind=='random':a=int(action_rng.integers(3))
            else:a={'scratch':0,'dense':0,'latent':1,'replay':2}[kind]
            last,g=roll(w,e,rr);w=apply(w,g,a,V,mm,xs);acts.append(a)
            if j==3:partial=test(w,e,seed,tid,62)
        after=test(w,e,seed,tid,63)
        envs.append((tid,e))
        # One shared replay random panel for computing forgetting as best-past minus final.
        old=[test(w,p,seed,k,64) for k,p in envs]
        initial.append(old[-1])
        memory=(memory+[bank(w,e)])[-8:]
        rows.append(dict(tid=tid,before=before,after4=partial,after20=after,previous_task_returns=old,actions=acts,
                         shifted=i>=len(tids)-len(tids)//3))
    final=np.array(rows[-1]['previous_task_returns'])
    k=len(tids)-1
    peak=np.array([max(row['previous_task_returns'][j] for row in rows[j:]) for j in range(k)])
    forget=float(np.mean(peak-final[:-1]))
    avg=lambda field,subset:float(np.mean([m[field] for m in subset]))
    return dict(rows=rows,forgetting=forget,retained=float(np.mean(final[:-1])),
                mean_after20=avg('after20',rows),mean_after4=avg('after4',rows),
                early_zero=rows[0]['before'],shift_after20=avg('after20',[a for a in rows if a['shifted']]),
                first4_mean=avg('after4',rows[:4]),final_return=float(np.mean(final)))
def save(p,o):p.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['dev','audit']);ap.add_argument('--out',default='raw');a=ap.parse_args()
    root=Path(a.out);root.mkdir(exist_ok=True)
    seeds=[11,29,47]; tids=range(301,317) if a.mode=='dev' else range(401,425)
    methods=('scratch','dense','latent','replay','meta','state_shuffle','random')
    allruns={}
    for seed in seeds:
        w,V=fit_source(seed);Q=train_q(seed,w,V)
        out={k:evaluate(seed,tids,w,V,Q,k) for k in methods}
        out['meta_policy']=Q.tolist()
        allruns[seed]=out
        save(root/f'{a.mode}_{seed}.json',out)
    measures=[k for k in allruns[seeds[0]]['meta'] if k!='rows']
    m={k:{f:float(np.mean([x[k][f] for x in allruns.values()])) for f in measures} for k in methods}
    best=max(('dense','latent','replay'),key=lambda k:m[k]['mean_after20']) if a.mode=='dev' else json.loads((root/'dev_summary.json').read_text())['fixed_dev_choice']
    d=dict(means=m,fixed_dev_choice=best,meta_minus_fixed_by_seed=[allruns[s]['meta']['mean_after20']-allruns[s][best]['mean_after20'] for s in seeds])
    save(root/f'{a.mode}_summary.json',d)
    print(json.dumps(d,indent=2))
if __name__=='__main__':main()
