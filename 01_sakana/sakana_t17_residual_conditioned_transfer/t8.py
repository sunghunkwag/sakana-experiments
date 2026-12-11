import argparse,json,subprocess
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from hybrid import load_upstream, make_hybrid, blob_sha

def data(g,n,k,shift=False):
    T=30 if shift else 24
    keys=torch.rand((n,8),generator=g).argsort(dim=1)[:,:k]
    y=torch.rand((n,8),generator=g).argsort(dim=1)[:,:k]
    times=torch.rand((n,13),generator=g).argsort(dim=1)[:,:k].sort(dim=1).values+1
    i=torch.arange(n)[:,None]
    d=F.one_hot(torch.randint(8,(n,T),generator=g),8).float()
    x=torch.zeros(n,T,17)
    x[:,:,:8]=d*(.8 if shift else .4)*(torch.rand((n,T,1),generator=g)<.27)
    x[i,times,:8]=F.one_hot(y,8).float()
    x[i,times,8:16]=F.one_hot(keys,8).float()
    x[i,times,16]=1.
    return x,keys,y

def oracle(x,keys):
    writes=x[:,:,16].bool()
    a=x[:,:,8:16].argmax(-1)
    v=x[:,:,:8].argmax(-1)
    hit=writes[:,None,:] & (a[:,None,:]==keys[:,:,None])
    assert bool((hit.sum(-1)==1).all())
    return v.gather(1,hit.long().argmax(-1))

def build(base):
    class Cell(base):
        def __init__(self):
            super().__init__(17,16,4,slots=4,use_ltm=True,use_plastic=False)
        def encode(self,x):
            s=self.initialize_state(); expiry=torch.full((len(x),),-1,dtype=torch.long)
            for i,v in enumerate(x.unbind(1)):
                z,tr,a,b,sync,ltm=self._expand_state(s,len(x))
                pre=self.synapses(torch.cat((v,z),dim=-1),weights_plastic=None)
                tr=torch.cat((tr[:,:,1:],pre.unsqueeze(-1)),dim=-1)
                _,nl=self.memory_updater(tr.transpose(1,2),ltm)
                expiry=torch.where(v[:,16].bool(),i+2,expiry)
                mem=torch.where((i<=expiry)[:,None,None],torch.lerp(ltm,nl,.5),ltm)
                s=(self.nlms(tr),tr,a,b,sync,mem)
            return s[-1]
    return Cell

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Embedding(8,16)
        self.k=nn.Linear(16,16)
        self.out=nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,8))
    def forward(self,m,key,route):
        z=self.k(m); q=self.q(key); score=(q@z.transpose(1,2))*.25
        if route=='wrong': score=score.roll(1,1)
        weight=score.softmax(-1)
        if route=='mean': weight=(weight*0+.25)
        return self.out(torch.cat((weight@z,q),dim=-1))

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
         d=a.upstream/k
         assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
         assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    g=torch.Generator().manual_seed(a.seed+18000)
    nsteps=2 if a.smoke else 360
    train=[data(g,32,2+i%2) for i in range(nsteps)]
    for x,k,y in train: assert torch.equal(oracle(x,k),y)
    fit={}
    for arm in ['route','mean']:
        torch.manual_seed(a.seed)
        c,h=C(),Reader()
        c.encode(train[0][0][:1,:3])
        ps=list(c.parameters())+list(h.parameters())
        opt=torch.optim.AdamW(ps,lr=.003)
        for x,k,y in train:
            opt.zero_grad()
            loss=F.cross_entropy(h(c.encode(x),k,arm).reshape(-1,8),y.flatten())
            assert bool(torch.isfinite(loss))
            loss.backward();torch.nn.utils.clip_grad_norm_(ps,1.);opt.step()
        fit[arm]=(c.eval(),h.eval())
    raw={}
    with torch.no_grad():
      for load in (3,4,5):
        x,k,y=data(torch.Generator().manual_seed(681233+load),16 if a.smoke else 512,load,load>3)
        assert torch.equal(oracle(x,k),y)
        d={'keys':k.tolist(),'gold':y.tolist(),'pred':{arm:[] for arm in ('route','mean','wrong','last','oracle')}}
        for idx in torch.arange(len(x)).split(64):
            xx,kk,yy=x[idx],k[idx],y[idx]
            for arm in ('route','mean'):
                c,h=fit[arm]
                m=c.encode(xx)
                d['pred'][arm].extend(h(m,kk,arm).argmax(-1).tolist())
                if arm=='route':d['pred']['wrong'].extend(h(m,kk,'wrong').argmax(-1).tolist())
            d['pred']['last'].extend(yy[:,-1:].expand_as(yy).tolist())
            d['pred']['oracle'].extend(oracle(xx,kk).tolist())
        raw[str(load)]=d
    with a.out.open('x') as f:json.dump(dict(seed=a.seed,params=sum(p.numel() for mod in fit['route'] for p in mod.parameters()),updates=nsteps,training_input_positions=nsteps*32*24,torch=torch.__version__,raw=raw),f,separators=(',',':'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--out',type=Path,required=True);main(p.parse_args())
