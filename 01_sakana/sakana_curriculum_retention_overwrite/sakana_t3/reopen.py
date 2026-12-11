import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from hybrid import load_upstream,make_hybrid
from experiment import build

def batch(g,n,w,d,two):
    y=torch.randint(8,(n,),generator=g); p=torch.randint(w,(n,),generator=g)
    other=(y+torch.randint(1,8,(n,),generator=g))%8
    q=w+d//2
    x=torch.zeros(w+d+2,n,10); j=torch.arange(n)
    x[p,j,:8]=nn.functional.one_hot(y,8).float();x[p,j,8]=1
    x[q,two,:8]=nn.functional.one_hot(other[two],8).float();x[q,two,8]=1
    x[-1,:,9]=1
    return x,torch.where(two,other,y)

def run(c,h,x,reopen):
    s=c.initialize_state(); expiry=torch.full((x.shape[1],),-1,dtype=torch.long)
    for i,v in enumerate(x):
        out,new=c(v,s)
        expiry=torch.where(v[:,8]>0,i+3,expiry)
        take=(i<=expiry) if reopen else torch.ones_like(expiry,dtype=torch.bool)
        s=(*new[:-1],torch.where(take[:,None,None],new[-1],s[-1].expand_as(new[-1])))
    return h(out)

def write_oracle(x):
    signal=x[:,:,8]>0
    times=torch.arange(len(x))[:,None]
    last=torch.where(signal,times,-1).amax(0)
    assert (last>=0).all()
    return x[last,torch.arange(x.shape[1]),:8].argmax(-1)

def check(c,h,seed):
    out={}
    with torch.no_grad():
        for d in (32,48):
            g=torch.Generator().manual_seed(seed+110000+d)
            scores={m:{f'{name}_{env}':0 for name in ('single','double') for env in ('clean','noisy')} for m in ('full','reopen')}
            for _ in range(8):
                for num in (1,2):
                    both=torch.full((32,),num==2)
                    x,y=batch(g,32,8,d,both)
                    assert torch.equal(write_oracle(x),y)
                    ix=torch.arange(8,len(x)-1,4)
                    dd=torch.randint(8,(len(ix),32),generator=g)
                    z=x.clone()
                    z[ix,:,:8]=torch.where(x[ix,:,8:9]>0,x[ix,:,:8],.5*nn.functional.one_hot(dd,8).float())
                    assert torch.equal(write_oracle(z),y)
                    name='single' if num==1 else 'double'
                    for m in scores:
                        for env,v in (('clean',x),('noisy',z)):
                            scores[m][f'{name}_{env}']+=int((run(c,h,v,m=='reopen').argmax(-1)==y).sum())
            out[str(d)]={m:{k:v/256 for k,v in sc.items()} for m,sc in scores.items()}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    g=torch.Generator().manual_seed(a.seed+1000)
    spec=[(w,ds[i%len(ds)]) for w,ds in ((1,(0,1,2,4)),(4,(1,2,4,8)),(8,(2,4,8,12,16))) for i in range(80)]
    both=torch.arange(16)%2==1
    data=[batch(g,16,w,d,both) for w,d in spec]
    with a.out.open('x') as f:
        for name in ('full','reopen'):
            torch.manual_seed(a.seed);c,h=C(True),nn.Linear(32,8)
            run(c,h,torch.zeros(2,1,10),name=='reopen')
            params=list(c.parameters())+list(h.parameters());opt=torch.optim.AdamW(params,lr=.002)
            t0=time.perf_counter()
            for x,y in data:
                assert torch.equal(write_oracle(x),y)
                opt.zero_grad(); loss=nn.functional.cross_entropy(run(c,h,x,name=='reopen'),y)
                assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
            t1=time.perf_counter()
            c.eval();h.eval()
            f.write(json.dumps(dict(seed=a.seed,train=name,params=sum(v.numel() for v in params),train_seconds=t1-t0,updates=len(data),tokens=16*sum(len(x) for x,y in data),accuracy=check(c,h,a.seed)))+'\n');f.flush()
if __name__=='__main__':main()
