import argparse,json,random,time
from pathlib import Path
import torch
from torch import nn
from hybrid import load_upstream,make_hybrid
ARMS={'SR':(False,False),'OR':(True,False),'SL':(False,True),'OL':(True,True)}

def build(base):
    class Cell(base):
        def __init__(self, use_read):
            super().__init__(10,16,4,slots=4,use_ltm=True,use_plastic=False)
            self.use_read=use_read
        def forward(self,x,state):
            b=x.shape[0]
            z,trace,alpha,beta,sync,ltm=self._expand_state(state,b)
            pre=self.synapses(torch.cat((x,z),dim=-1),weights_plastic=None)
            tr=torch.cat((trace[:,:,1:],pre.unsqueeze(-1)),dim=-1)
            stm,nl=self.memory_updater(tr.transpose(1,2),ltm)
            mem=self.nlms(stm.transpose(1,2)); raw=self.nlms(tr)
            read=ltm.mean(1)
            return torch.cat((mem,read if self.use_read else raw),dim=1),(raw,tr,alpha,beta,sync,torch.lerp(ltm,nl,.25))
    return Cell

def batch(g,n,window,delay):
    y=torch.randint(8,(n,),generator=g)
    cue=torch.randint(window,(n,),generator=g)
    x=torch.zeros(window+delay+1,n,10)
    j=torch.arange(n)
    x[cue,j,:8]=nn.functional.one_hot(y,8).float()
    x[cue,j,8]=1
    x[-1,:,9]=1
    return x,y

def logits(cell,head,x,swap=False):
    s=cell.initialize_state()
    for i,v in enumerate(x):
        if swap and i==len(x)-1:
            s=(*s[:-1],s[-1].roll(1,0))
        out,s=cell(v,s)
    return head(out)

def test(cell,head,seed,delays,long=False,smoke=False):
    vals={}
    batches=1 if smoke else 8
    with torch.no_grad():
        for d in delays:
            g=torch.Generator().manual_seed(seed+10000+d+100000*long)
            n=torch.Generator().manual_seed(seed+30000+d)
            modes=('clean','periodic','burst','swap') if long else ('clean',)
            cnt=dict.fromkeys(modes,0)
            for _ in range(batches):
                x,y=batch(g,32,8,d)
                for mode in modes:
                    zz=x
                    if mode in ('periodic','burst'):
                        zz=x.clone()
                        idx=torch.arange(8,x.shape[0]-1,4) if mode=='periodic' else torch.arange(x.shape[0]-1-(d+3)//4,x.shape[0]-1)
                        assert len(idx)==(d+3)//4 and (zz[idx,:,8:]==0).all()
                        z=torch.randint(8,(len(idx),32),generator=n)
                        zz[idx,:,:8]=.5*nn.functional.one_hot(z,8).float()
                    cnt[mode]+=int((logits(cell,head,zz,mode=='swap').argmax(-1)==y).sum())
            vals[str(d)]={k:v/(32*batches) for k,v in cnt.items()}
    return vals

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--long',nargs='+',choices=ARMS)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--ckpt',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    Cell=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    spec=[(w,ds[i%len(ds)]) for w,ds in ((1,(0,1,2,4)),(4,(1,2,4,8)),(8,(2,4,8,12,16))) for i in range(80)]
    dgen=torch.Generator().manual_seed(a.seed+1000)
    bank=[batch(dgen,16,w,d) for w,d in spec]
    shuffled=list(range(len(bank)));random.Random(a.seed+40000).shuffle(shuffled)
    updates=3 if a.smoke else len(bank)
    with a.out.open('x') as f:
        for arm in (a.long or ARMS):
            order,read=ARMS[arm]
            torch.manual_seed(a.seed); cell,head=Cell(read),nn.Linear(32,8)
            logits(cell,head,torch.zeros(2,1,10))
            params=list(cell.parameters())+list(head.parameters())
            t0=time.perf_counter(); log=[]
            if a.long:
                state=torch.load(a.ckpt/f'{a.seed}-{arm}.pt',weights_only=True,map_location='cpu')
                cell.load_state_dict(state[0]);head.load_state_dict(state[1])
            else:
                opt=torch.optim.AdamW(params,lr=.002)
                ix=list(range(len(bank))) if order else shuffled
                correct=0
                for i,j in enumerate(ix[:updates]):
                    x,y=bank[j]; opt.zero_grad(); pred=logits(cell,head,x); loss=nn.functional.cross_entropy(pred,y)
                    assert torch.isfinite(loss)
                    loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
                    correct+=int((pred.detach().argmax(-1)==y).sum())
                    if (i+1)%80==0:
                        log.append(correct/(80*16));correct=0
                if a.ckpt:
                    torch.save((cell.state_dict(),head.state_dict()),a.ckpt/f'{a.seed}-{arm}.pt')
            elapsed=time.perf_counter()-t0
            cell.eval();head.eval()
            out=test(cell,head,a.seed,(32,48) if a.long else (4,8),bool(a.long),a.smoke)
            f.write(json.dumps(dict(seed=a.seed,arm=arm,accuracy=out,train_acc_blocks=log,params=sum(q.numel() for q in params),updates=updates,tokens_per_training_run=16*sum(x.shape[0] for x,y in bank),seconds=elapsed))+'\n');f.flush()
if __name__=='__main__': main()
