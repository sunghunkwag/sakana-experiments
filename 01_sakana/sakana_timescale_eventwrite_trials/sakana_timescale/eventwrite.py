import argparse, json, time, sys
from pathlib import Path
import torch
from torch import nn
ARM={name:(.25,1.,name.startswith('RR')) for name in ('MEMevent','MEMsham','MEMfixed','RRevent','RRsham','RRfixed')}

def make_cell(base):
    class Cell(base):
        def __init__(self, arm):
            super().__init__(10,16,4,slots=4,use_ltm=True,use_plastic=ARM[arm][2])
            self.memory_rate,self.plastic_rate,_=ARM[arm]
        def forward(self, x, state, rate):
            b=x.shape[0]
            z, trace, alpha, beta, sync, ltm=self._expand_state(state,b)
            wp=sync.reshape(b,self.d_model,self.d_model) if self.use_plastic else None
            pre=self.synapses(torch.cat((x,self.dropout(z)),dim=-1),weights_plastic=wp)
            trace=torch.cat((trace[:,:,1:],pre.unsqueeze(-1)),dim=-1)
            stm, new_ltm=self.memory_updater(trace.transpose(1,2),ltm)
            mem=self.nlms(stm.transpose(1,2))
            raw=self.nlms(trace)
            new_sync,alpha,beta=self.synchronizer(raw,alpha,beta)
            return mem,(raw,trace,alpha,beta,torch.lerp(sync,new_sync,self.plastic_rate),torch.lerp(ltm,new_ltm,rate[:,None,None]))
    return Cell

def predict(cell,head,x,rate):
    state=cell.initialize_state()
    for i,inp in enumerate(x):
        out,state=cell(inp,state,rate[i])
    return head(out)

def dataset(g,n,delay,arm):
    y=torch.randint(8,(n,),generator=g)
    event=torch.randint(8,(n,),generator=g)
    sham=(event+torch.randint(1,8,(n,),generator=g))%8
    x=torch.zeros(8+delay+1,n,10)
    j=torch.arange(n)
    x[event,j,:8]=nn.functional.one_hot(y,8).float()
    x[event,j,8]=1; x[-1,:,9]=1
    rate=torch.full(x.shape[:2],.25)
    if arm.endswith('event'): rate[event,j]=1.
    if arm.endswith('sham'): rate[sham,j]=1.
    return x,y,rate

def noisy(x,g):
    z=x.clone()
    idx=torch.arange(1,x.shape[0]-1,4)
    draw=torch.randint(8,(len(idx),x.shape[1]),generator=g)
    fill=.5*nn.functional.one_hot(draw,8).float()
    z[idx,:,:8]=torch.where(x[idx,:,8:9]==1,x[idx,:,:8],fill)
    return z

def main():
    p=argparse.ArgumentParser(); p.add_argument('--original',type=Path,required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    sys.path.insert(0,str(a.original.resolve()))
    from hybrid import load_upstream,make_hybrid
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    cellcls=make_cell(make_hybrid(*load_upstream(a.original/'upstream/cmm',a.original/'upstream/plastic')))
    with a.output.open('x') as f:
        for arm in ARM:
            torch.manual_seed(a.seed); g=torch.Generator().manual_seed(a.seed+1000)
            cell,head=cellcls(arm),nn.Linear(16,8)
            z0=torch.zeros(1,1,10)
            predict(cell,head,z0,torch.full((1,1),.25))
            params=list(cell.parameters())+list(head.parameters()); opt=torch.optim.AdamW(params,lr=.002)
            start=time.perf_counter(); steps=2 if a.smoke else 80
            for i in range(steps):
                x,y,rate=dataset(g,16,(4,8,12,16)[i%4],arm); opt.zero_grad()
                loss=nn.functional.cross_entropy(predict(cell,head,x,rate),y)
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
                        x,y,rate=dataset(dg,32,delay,arm); nx=noisy(x,ng)
                        assert torch.equal(x[x[:,:,8]==1],nx[x[:,:,8]==1]) and torch.equal(x[-1],nx[-1])
                        assert torch.all((rate==1).sum(0)==(0 if arm.endswith('fixed') else 1))
                        for j,v in enumerate((x,nx)):
                            counts[j]+=int((predict(cell,head,v,rate).argmax(-1)==y).sum())
                    acc[str(delay)]=dict(clean=counts[0]/(32*batches),noise=counts[1]/(32*batches),n=32*batches)
            f.write(json.dumps(dict(seed=a.seed,arm=arm,params=sum(v.numel() for v in params),steps=steps,train_seconds=sec,accuracy=acc))+'\n');f.flush()

if __name__=='__main__': main()
