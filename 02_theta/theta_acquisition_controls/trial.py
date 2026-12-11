import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from theta import WeightSpacePipeline
from theta.configuration import ThetaConfig
from theta.windowing import Window
import base

KEY='classifier.out_proj.weight'
def torchhead(w):
    return torch.nn.functional.pad(torch.as_tensor(w.copy(),dtype=torch.float32),(0,247))
class Chart:
 def __init__(self,p,w0,V):
    self.p=p
    self.anchor=torch.as_tensor(w0.copy(),dtype=torch.float32)
    self.states=[w0]+[w0+.18*d.reshape(3,9) for d in V]+[w0-.18*d.reshape(3,9) for d in V]
    x=p.prepare_state({KEY:torchhead(w0)})[0]
    n=int(x.mask.any(-1).sum()); assert n==3
    self.window=Window(x.tokens[:n],x.mask[:n],x.pos[:n],{k:v[:n] for k,v in x.signals.items()})
    self.pos=self.window.pos
    self.sig=self.window.signals
    # Official tokenization for every padded actor and its latent perturbation.
    t=[p.tokenizer.tokenize({KEY:torchhead(y)})[0] for y in self.states]
    with torch.no_grad():
      z=torch.stack(p.model.encode(t,[self.pos]*len(t),signals=[self.sig]*len(t),batch_size=4))
    self.z0=z[0].clone()
    enc=z[1:7]-z[7:13]
    _,sv,vh=torch.linalg.svd(enc.reshape(6,-1),full_matrices=False)
    assert torch.isfinite(sv).all() and sv.min()>1e-8
    U=vh.reshape(6,3,-1)
    with torch.no_grad():
      yy=self.decode(torch.cat([self.z0[None],self.z0+.07*U,self.z0-.07*U]))
    self.dec0=yy[0].clone()
    J=((yy[1:7]-yy[7:13])/.14).reshape(6,-1)
    u,s,v=torch.linalg.svd(J,full_matrices=False)
    assert s.min()>1e-7
    self.basis=((u.T@U.reshape(6,-1))/s[:,None]).reshape(6,3,-1)
    self.V=v.double().numpy()
    self.s=s.tolist()
 def decode(self,z):
    n=len(z)
    sig={k:v.unsqueeze(0).expand(n,*v.shape) for k,v in self.sig.items()}
    out=self.p.model.decode(z,self.pos,signals=sig,batch_size=4)
    return out[:,:,:9]
 def corrected(self,c):
    z=self.z0+torch.einsum('k,kij->ij',c,self.basis)
    return self.anchor+self.decode(z[None])[0]-self.dec0
 def rec_err(self):
    return float(torch.linalg.norm(self.anchor-self.dec0)/torch.linalg.norm(self.anchor))
def short(seed,w0,V,C):
    out=[]
    for tid in range(551,557):
      e=base.env(tid,shift=(tid%2==0))
      w=w0.copy(); c=torch.zeros(6,requires_grad=True)
      wtheta=C.corrected(c)
      assert np.allclose(wtheta.detach().numpy(),w0,atol=2e-6)
      start=base.test(w0,e,seed,tid,901)
      for rr in base.streams(seed,tid,902,4):
        _,g=base.roll(w,e,rr)
        w=base.apply(w,g,1,V,None,None)
        _,gt=base.roll(wtheta.detach().double().numpy(),e,rr)
        grad,=torch.autograd.grad((wtheta*torch.tensor(np.clip(gt,-2,2),dtype=torch.float32)).sum(),c)
        assert torch.isfinite(grad).all()
        c=(c.detach()+.24*grad).clamp(-2,2).requires_grad_(True)
        wtheta=C.corrected(c)
      out.append([tid,start,base.test(C.dec0.double().numpy(),e,seed,tid,903),
                  base.test(w,e,seed,tid,903),base.test(wtheta.detach().double().numpy(),e,seed,tid,903),
                  float(c.detach().norm())])
    return out
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def setup(loc):
    config=ThetaConfig(**json.loads((Path(loc)/'model/config.json').read_text()))
    p=WeightSpacePipeline.from_pretrained(loc,local_files_only=True,config=config).to('cpu')
    p.model.eval().requires_grad_(False)
    return p
def main():
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint');p.add_argument('--threads',type=int,default=3);p.add_argument('--smoke',action='store_true');p.add_argument('--out',default='raw')
    a=p.parse_args();torch.set_num_threads(a.threads)
    loc=Path(a.out);loc.mkdir(exist_ok=True)
    ck=setup(a.checkpoint)
    raw={}
    for seed in ([11] if a.smoke else [11,29,47]):
      w,V=base.fit_source(seed); C=Chart(ck,w,V)
      print(seed,'true checkpoint relative reconstruct',C.rec_err(),'singular',C.s,flush=True)
      S=short(seed,w,V,C) if seed in [11,29] else []
      x=dict(rec_rel=C.rec_err(),sigma=C.s,exact_short=S)
      if not a.smoke:
        ts=range(501,525)
        q0=base.train_q(seed,w,V);q1=base.train_q(seed,w,C.V)
        for k,v,b,q in [('dense','dense',V,q0),('pca','latent',V,q0),('theta','latent',C.V,q1),
          ('pca_meta','meta',V,q0),('theta_meta','meta',C.V,q1),('theta_shuffled','state_shuffle',C.V,q1),('theta_replay','replay',C.V,q1)]:
          x[k]=base.evaluate(seed,ts,w,b,q,v)
      save(loc/f"{'smoke' if a.smoke else 'audit'}_{seed}.json",x)
      print(seed,[(k,round(v['mean_after20'],4)) for k,v in x.items() if isinstance(v,dict)],flush=True)
      raw[seed]=x
    if not a.smoke:
      m=['dense','pca','theta','pca_meta','theta_meta','theta_shuffled','theta_replay']
      fields=['mean_after4','mean_after20','forgetting','retained','shift_after20']
      out=dict(means={k:{f:float(np.mean([z[k][f] for z in raw.values()])) for f in fields} for k in m},
           theta_minus_pca=[z['theta']['mean_after20']-z['pca']['mean_after20'] for z in raw.values()],
           reconstruction_error=[z['rec_rel'] for z in raw.values()],
           exact_short_means=np.mean([t[1:] for z in raw.values() for t in z['exact_short']],axis=0).tolist())
      save(loc/'summary.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
