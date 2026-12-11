import argparse,json,time
from pathlib import Path
import torch
from torch import nn
from hybrid import load_upstream,make_hybrid
from experiment import build

ARMS=('reopen','partial','sham')

def batch(g,n,w,d,two):
    before=torch.randint(8,(n,),generator=g)
    first=torch.randint(w,(n,),generator=g)
    after=(before+torch.randint(1,8,(n,),generator=g))%8
    second=w+3+d//2+torch.randint(3,(n,),generator=g)
    x=torch.zeros(w+d+14,n,10); j=torch.arange(n)
    x[first,j,:8]=nn.functional.one_hot(before,8).float();x[first,j,8]=1
    x[second[two],j[two],:8]=nn.functional.one_hot(after[two],8).float();x[second[two],j[two],8]=1
    x[-1,:,9]=1
    return x,torch.where(two,after,before),before

def run(cell,head,x,arm):
    b=x.shape[1]
    s=cell.initialize_state()
    pending=torch.full((b,),-10,dtype=torch.long)
    expiry=torch.full((b,),-1,dtype=torch.long)
    seen=torch.zeros(b,dtype=torch.bool)
    for i,v in enumerate(x):
        marker=v[:,8]>0
        second=marker & seen
        seen=seen|marker
        expiry=torch.where(marker,i+3,expiry)
        pending=torch.where(second,i+5,pending)
        isreset=second if arm=='partial' else (pending==i)
        isreset=isreset & (arm!='reopen')
        ltm=s[-1].expand(b,-1,-1)
        s=(*s[:-1],torch.where(isreset[:,None,None],ltm*.35,ltm))
        out,ns=cell(v,s)
        take=(i<=expiry)
        s=(*ns[:-1],torch.where(take[:,None,None],ns[-1],s[-1]))
    return head(out)

def check(cell,head,seed,arm,smoke):
    vals={}
    nb=1 if smoke else 8
    for d in (32,48):
        g=torch.Generator().manual_seed(seed+175100+d)
        c={f'{k}_{sc}_{m}':0 for k in ('single','double') for sc in ('clean','noisy') for m in ('correct','old')}
        for _ in range(nb):
            for double in (False,True):
                x,y,old=batch(g,32,8,d,torch.full((32,),double))
                wins=x[:,:,8]>0
                steps=torch.arange(len(x))[:,None]
                last=torch.where(wins,steps,-1).amax(0)
                assert torch.equal(x[last,torch.arange(32),:8].argmax(-1),y)
                idx=torch.arange(8,len(x)-1,4)
                z=x.clone()
                zz=.5*nn.functional.one_hot(torch.randint(8,(len(idx),32),generator=g),8).float()
                z[idx,:,:8]=torch.where(x[idx,:,8:9]>0,x[idx,:,:8],zz)
                assert torch.equal(z[last,torch.arange(32),:8].argmax(-1),y)
                pre='double' if double else 'single'
                for sc,ex in [('clean',x),('noisy',z)]:
                    p=run(cell,head,ex,arm).argmax(-1)
                    c[f'{pre}_{sc}_correct']+=int((p==y).sum())
                    c[f'{pre}_{sc}_old']+=int((p==old).sum())
        vals[str(d)]={k:v/(32*nb) for k,v in c.items()}
    return vals

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    g=torch.Generator().manual_seed(a.seed+1000)
    two=torch.arange(16)%2==1
    spec=[(w,ds[i%len(ds)]) for w,ds in ((1,(0,1,2,4)),(4,(1,2,4,8)),(8,(2,4,8,12,16))) for i in range(80)]
    data=[batch(g,16,w,d,two) for w,d in spec]
    if a.smoke: data=data[:2]
    with a.out.open('x') as f:
        for arm in ARMS:
            torch.manual_seed(a.seed);cell,head=C(True),nn.Linear(32,8)
            run(cell,head,data[0][0][:1,:1],arm)
            params=list(cell.parameters())+list(head.parameters());opt=torch.optim.AdamW(params,lr=.002)
            time0=time.perf_counter()
            for x,y,_ in data:
                opt.zero_grad(); loss=nn.functional.cross_entropy(run(cell,head,x,arm),y)
                assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
            tt=time.perf_counter()-time0
            cell.eval();head.eval()
            with torch.no_grad(): score=check(cell,head,a.seed,arm,a.smoke)
            f.write(json.dumps(dict(seed=a.seed,arm=arm,accuracy=score,params=sum(v.numel() for v in params),updates=len(data),tokens=16*sum(len(x) for x,y,o in data),seconds=tt))+'\n'); f.flush()
if __name__=='__main__':main()

