import argparse, json, time, sys
from pathlib import Path
import torch
from torch import nn
ARM={'RR11':(1.,1.,True),'RRq1':(.25,1.,True),'RR1q':(1.,.25,True),'RRqq':(.25,.25,True),'MEM1':(1.,1.,False),'MEMq':(.25,1.,False)}

def make_cell(base):
    class Cell(base):
        def __init__(self, arm):
            super().__init__(10,16,4,slots=4,use_ltm=True,use_plastic=ARM[arm][2])
            self.memory_rate,self.plastic_rate,_=ARM[arm]
        def forward(self, x, state):
            b=x.shape[0]
            z, trace, alpha, beta, sync, ltm=self._expand_state(state,b)
            wp=sync.reshape(b,self.d_model,self.d_model) if self.use_plastic else None
            pre=self.synapses(torch.cat((x,self.dropout(z)),dim=-1),weights_plastic=wp)
            trace=torch.cat((trace[:,:,1:],pre.unsqueeze(-1)),dim=-1)
            stm, new_ltm=self.memory_updater(trace.transpose(1,2),ltm)
            mem=self.nlms(stm.transpose(1,2))
            raw=self.nlms(trace)
            new_sync,alpha,beta=self.synchronizer(raw,alpha,beta)
            return mem,(raw,trace,alpha,beta,torch.lerp(sync,new_sync,self.plastic_rate),torch.lerp(ltm,new_ltm,self.memory_rate))
    return Cell

def predict(cell,head,x):
    state=cell.initialize_state()
    for inp in x:
        out,state=cell(inp,state)
    return head(out)

def noisy(x, g):
    z=x.clone()
    idx=torch.arange(1,x.shape[0]-1,4)
    draw=torch.randint(8,(len(idx),x.shape[1]),generator=g)
    z[idx,:,:8]=0.5*nn.functional.one_hot(draw,8).float()
    return z

def main():
    p=argparse.ArgumentParser(); p.add_argument('--original',type=Path,required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    sys.path.insert(0,str(a.original.resolve()))
    from hybrid import load_upstream,make_hybrid
    from benchmark import batch
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    cellcls=make_cell(make_hybrid(*load_upstream(a.original/'upstream/cmm',a.original/'upstream/plastic')))
    with a.output.open('x') as f:
        for arm in ARM:
            torch.manual_seed(a.seed); g=torch.Generator().manual_seed(a.seed+1000)
            cell,head=cellcls(arm),nn.Linear(16,8)
            z0=torch.zeros(1,1,10)
            predict(cell,head,z0)
            params=list(cell.parameters())+list(head.parameters()); opt=torch.optim.AdamW(params,lr=.002)
            start=time.perf_counter(); steps=2 if a.smoke else 80
            for i in range(steps):
                x,y=batch(g,16,(4,8,12,16)[i%4]); opt.zero_grad()
                loss=nn.functional.cross_entropy(predict(cell,head,x),y)
                assert torch.isfinite(loss)
                loss.backward(); torch.nn.utils.clip_grad_norm_(params,1); opt.step()
            sec=time.perf_counter()-start
            cell.eval(); head.eval(); acc={}
            with torch.no_grad():
                for delay in (32,48):
                    dg=torch.Generator().manual_seed(a.seed+10000+delay)
                    ng=torch.Generator().manual_seed(a.seed+20000+delay)
                    counts=[0,0]
                    batches=1 if a.smoke else 8
                    for _ in range(batches):
                        x,y=batch(dg,32,delay); nx=noisy(x,ng)
                        assert torch.equal(x[0],nx[0]) and torch.equal(x[-1],nx[-1])
                        for j,v in enumerate((x,nx)):
                            counts[j]+=int((predict(cell,head,v).argmax(-1)==y).sum())
                    acc[str(delay)]=dict(clean=counts[0]/(32*batches),noise=counts[1]/(32*batches),n=32*batches)
            f.write(json.dumps(dict(seed=a.seed,arm=arm,params=sum(v.numel() for v in params),steps=steps,train_seconds=sec,accuracy=acc))+'\n');f.flush()

if __name__=='__main__': main()
