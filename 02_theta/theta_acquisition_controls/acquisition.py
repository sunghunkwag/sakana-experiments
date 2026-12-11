import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import base,trial

def prepare(model,w,v,seed):
    c=trial.Chart(model,w,v)
    z=c.z0.clone().requires_grad_(True)
    y=c.decode(z[None]).flatten()
    J=torch.stack([torch.autograd.grad(t,z,retain_graph=True)[0].flatten() for t in y]).detach().numpy().astype(float)
    A=J@J.T
    ev=np.maximum(np.linalg.eigvalsh(A),0)
    r=np.random.default_rng(seed+5571)
    Q,R=np.linalg.qr(r.normal(size=(27,27)))
    Q*=np.sign(np.diag(R))
    Q2,R2=np.linalg.qr(r.normal(size=(27,27)))
    Q2*=np.sign(np.diag(R2))
    assert np.allclose(np.linalg.eigvalsh((Q*ev)@Q.T),ev)
    return {'frozen':None,'dense':np.eye(27),'pca':v.T@v,'theta_rank6':c.V.T@c.V,
            'random_rank6':Q2[:,:6]@Q2[:,:6].T,'theta_full':A,'random_spectrum':(Q*ev)@Q.T,
            'scratch_dense':np.eye(27),'scratch_frozen':None},np.sqrt(ev).tolist()
def update(w,g,M):
    if M is None:return w
    a=np.clip(g,-2,2).flatten()
    b=M@a
    if np.linalg.norm(b)<1e-12:return w
    b=b*(np.linalg.norm(a)/np.linalg.norm(b))
    return np.clip(w+.24*b.reshape(3,9),-8,8)
def environment(tid,reverse):
    e=list(base.env(tid))
    if reverse:
        e[1]=-e[0]
        # Task changes include traps and stochastic dynamics, not only a new RNG draw.
        e[2]=min(.38,e[2]+.07);e[4]=min(.95,e[4]+.12)
    return tuple(e)
def test(w,e,seed,t,k):return base.test(w,e,seed,t,k)
def eval_arm(seed,label,source,M):
    w_init=np.zeros_like(source) if label.startswith('scratch') else source.copy()
    ss=[]
    for j,t in enumerate(range(601,617)):
        e=environment(t,j>=8);w=w_init.copy()
        o=[test(w,e,seed,t,65)]
        for rr in base.streams(seed,t,12,4):
            _,g=base.roll(w,e,rr);w=update(w,g,M);o.append(test(w,e,seed,t,65))
        ss.append(o)
    w=w_init.copy(); tasks=[]; temporal=[]
    for j,t in enumerate(range(651,675)):
        e=environment(t,j>=12)
        for rr in base.streams(seed,t,16,16):
            _,g=base.roll(w,e,rr);w=update(w,g,M)
        tasks.append((t,e))
        temporal.append([test(w,v,seed,k,72) for k,v in tasks])
    final=np.array(temporal[-1]);prev=np.array(temporal[11])
    x=np.asarray(ss)
    return dict(reset=ss,stream=temporal,zero=float(x[:,0].mean()),auc=float(x[:,1:].mean()),
          shifted_auc=float(x[8:,1:].mean()),matched_return=float(x[:8,1:].mean()),
          old_drop=float(np.mean(prev-final[:12])),old_final=float(final[:12].mean()),
          end_reversal_return=float(final[12:].mean()))
def save(path,z):path.write_text(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('--out',default='acquisition/raw');a=p.parse_args()
    d=Path(a.out);d.mkdir(parents=True,exist_ok=True);torch.set_num_threads(3)
    model=trial.setup(a.model); all=[]
    for s in [11,29,47]:
        w,v=base.fit_source(s);start=time.perf_counter();M,sv=prepare(model,w,v,s)
        secs=time.perf_counter()-start;x={}
        for k,m in M.items():
            z=time.perf_counter(); x[k]=eval_arm(s,k,w,m); x[k]['elapsed_s']=time.perf_counter()-z
        out=dict(seed=s,decoder_geometry_seconds=secs,sv=sv,arms=x)
        save(d/f'{s}.json',out);all.append(out)
    arms=list(all[0]['arms'])
    ms={k:{f:float(np.mean([a['arms'][k][f] for a in all])) for f in ('zero','auc','shifted_auc','old_drop','old_final','end_reversal_return')} for k in arms}
    for k in arms:
        ms[k]['excess']=ms[k]['auc']-ms['frozen' if not k.startswith('scratch') else 'scratch_frozen']['auc']
        ms[k]['shift_excess']=ms[k]['shifted_auc']-ms['frozen' if not k.startswith('scratch') else 'scratch_frozen']['shifted_auc']
    cs=['dense','pca','random_rank6','random_spectrum']
    b=max(cs,key=lambda k:ms[k]['excess'])
    for k in ['theta_full','theta_rank6']:
        delta=[y['arms'][k]['auc']-y['arms'][b]['auc'] for y in all]
        ms[k]['difference_against_best_by_seed']=delta
        ms[k]['promoted']=bool(np.mean(delta)>=.03 and min(delta)>0 and ms[k]['old_drop']<=ms[b]['old_drop']+.03)
    out=dict(best_control=b,means=ms,total_online_episodes_per_arm=3*(16*4+24*16),source_episodes_per_seed=16*65)
    save(d/'summary.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
