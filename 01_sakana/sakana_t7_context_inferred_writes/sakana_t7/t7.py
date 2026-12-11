import argparse, hashlib, json, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hybrid import load_upstream, make_hybrid, blob_sha

def fixture(lags):
    seq=[]; meta=[]
    for lag in lags:
      for t in (11,13,17):
       for old in range(8):
        for new in range(8):
         if old==new: continue
         for a in range(2):
          for b in range(2):
           v=np.zeros((24,14),np.float32)
           v[0,old]=v[0,12]=v[23,13]=v[t,new]=v[t,10+b]=v[t-lag,8+a]=1.
           for i in range(1,23):
            if i not in (t,t-lag) and (i+old+new)%4==0: v[i,(old+3*new+5*i)%8]=.5
           seq.append(v); meta.append((t,old,new,int(a==b),lag))
    return torch.from_numpy(np.stack(seq)),torch.tensor(meta)

def audit(x,m):
    for cols,expected in (([],1.),([8,9],.5),([10,11],.5),([8,9,10,11],.5),(None,.5)):
        counts={}
        for v,(t,_,_,y,_) in zip(x.numpy(),m.tolist()):
            z=v[t:t+1].copy() if cols is None else v[:t+1].copy()
            if cols:z[:,cols]=0
            n=counts.setdefault(z.tobytes(),[0,0]);n[y]+=1
        assert sum(map(max,counts.values()))/len(m)==expected

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.r=nn.GRU(14,12,batch_first=True); self.h=nn.Linear(12,1)
    def forward(self,x,t):
        z,_=self.r(x)
        return self.h(z[torch.arange(len(x)),t]).flatten()

def build(base):
    class Cell(base):
        def __init__(self):
            super().__init__(14,16,4,slots=4,use_ltm=True,use_plastic=False)
        def forward(self,x,state):
            z,tr,a,b,sync,ltm=self._expand_state(state,len(x))
            pre=self.synapses(torch.cat((x,z),dim=-1),weights_plastic=None)
            tr=torch.cat((tr[:,:,1:],pre.unsqueeze(-1)),dim=-1)
            stm,nl=self.memory_updater(tr.transpose(1,2),ltm)
            return torch.cat((self.nlms(stm.transpose(1,2)),ltm.mean(1)),dim=1),(self.nlms(tr),tr,a,b,sync,torch.lerp(ltm,nl,.25))
    return Cell

def memory(cell,head,x,t,write,mode):
    s=cell.initialize_state()
    for i,v in enumerate(x.unbind(1)):
        ltm=s[-1].expand(len(x),-1,-1)
        reset=write & ((i==t) if mode=='partial' else (i==t+5)) if mode!='none' else torch.zeros_like(write)
        s=(*s[:-1],torch.where(reset[:,None,None],ltm*.35,ltm))
        out,ns=cell(v,s)
        take=(i<4)|(write & (i>=t)&(i<t+4))
        s=(*ns[:-1],torch.where(take[:,None,None],ns[-1],s[-1]))
    return head(out)

def run(args):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    spec=json.loads(Path('UPSTREAM.json').read_text())
    for k,v in spec.items():
         d=args.upstream/k
         assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
         assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(args.upstream/'cmm',args.upstream/'plastic')))
    dev,md=fixture((2,4)); test,mt=fixture((3,5)); audit(dev,md);audit(test,mt)
    seed=args.seed
    batches=torch.randint(len(dev),(2 if args.smoke else 320,32),generator=torch.Generator().manual_seed(17000+seed))
    fit={}
    for variant in ('partial','none'):
        torch.manual_seed(seed)
        c,h=C(),nn.Linear(32,8)
        memory(c,h,dev[:1,:1],md[:1,0],md[:1,3].bool(),variant)
        p=list(c.parameters())+list(h.parameters())
        opt=torch.optim.AdamW(p,lr=.002)
        for idx in batches:
            x=dev[idx]; t,old,new,y,_=md[idx].T
            opt.zero_grad()
            loss=F.cross_entropy(memory(c,h,x,t,y.bool(),variant),torch.where(y.bool(),new,old))
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(p,1);opt.step()
        fit[variant]=(c.eval(),h.eval())
    torch.manual_seed(seed+123)
    g=Gate(); opt=torch.optim.AdamW(g.parameters(),lr=.01)
    for idx in batches:
        t,_,_,y,_=md[idx].T
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(g(dev[idx],t),y.float())
        loss.backward();opt.step()
    g.eval()
    outputs={}
    with torch.no_grad():
        for idx in torch.arange(32 if args.smoke else len(test)).split(64):
            x=test[idx]; t,old,new,y,lag=mt[idx].T
            xcut=x.clone(); xcut[:,:,8:10]=0.
            oracle=y.bool()
            equal=x[:,:,8:10].amax(dim=1).argmax(dim=1)==x[torch.arange(len(idx)),t,10:12].argmax(dim=1)
            assert torch.equal(oracle,equal)
            assert torch.allclose(g(x,t),g(x.masked_fill((torch.arange(x.shape[1])[None,:]>t[:,None])[:,:,None],0),t),atol=1e-6,rtol=1e-6)
            for arm,variant,mode,w in [
                 ('learned','partial','partial',g(x,t)>0),
                 ('context_removed','partial','partial',g(xcut,t)>0),
                 ('oracle','partial','partial',oracle),
                 ('equality','partial','partial',equal),
                 ('no_reset','none','none',equal),
                 ('same_weight_no_reset','partial','none',equal),
                 ('late_sham','partial','late',equal)]:
                if arm=='equality':
                    outputs[arm]=outputs['oracle'].copy()
                    continue
                p=memory(*fit[variant],x,t,w,mode).argmax(dim=-1)
                outputs.setdefault(arm,[]).extend(torch.stack([p,w.long()],dim=-1).tolist())
    return dict(seed=seed,torch=torch.__version__,memory_params=sum(p.numel() for mod in fit['partial'] for p in mod.parameters()),gate_params=sum(p.numel() for p in g.parameters()),updates=len(batches),tokens=int(len(batches)*32*24),data_sha=hashlib.sha256(test.numpy().tobytes()).hexdigest(),meta=mt[:32 if args.smoke else len(test)].tolist(),outputs=outputs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=run(a)
    with a.out.open('x') as f: json.dump(result,f,separators=(',',':'))
