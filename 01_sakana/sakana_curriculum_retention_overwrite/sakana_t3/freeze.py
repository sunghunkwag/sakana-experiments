import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from hybrid import load_upstream, make_hybrid
from experiment import build, batch, logits, test

def forward(cell,head,x,start,mode):
    s=cell.initialize_state()
    stop=start+3
    if mode=='sham': stop=stop.roll(1)
    for i,v in enumerate(x):
        out,new=cell(v,s)
        old_ltm=s[-1].expand_as(new[-1])
        keep=torch.ones_like(stop,dtype=torch.bool) if mode=='full' else i<=stop
        s=(*new[:-1],torch.where(keep[:,None,None],new[-1],old_ltm))
    return head(out)

def evaluate(cell,head,seed):
    modes=('full','freeze','sham')
    scenarios=('clean','periodic','burst','overwrite'); results={}
    with torch.no_grad():
        for d in (32,48):
            counts={m:dict.fromkeys(scenarios,0) for m in modes}
            g=torch.Generator().manual_seed(seed+90100+d)
            for _ in range(8):
                x,y=batch(g,32,8,d)
                cue=x[:,:,8].argmax(0)
                payload=torch.randint(8,(d//4,32),generator=g)
                overwrite=(y+torch.randint(1,8,(32,),generator=g))%8
                for sc in scenarios:
                    xx=x.clone()
                    if sc in ('periodic','burst'):
                        idx=torch.arange(8,8+d,4) if sc=='periodic' else torch.arange(8+d-d//4,8+d)
                        xx[idx,:,:8]=.5*nn.functional.one_hot(payload,8).float()
                    if sc=='overwrite':
                        p=8+d//2
                        xx[p,:,:8]=nn.functional.one_hot(overwrite,8).float()
                        xx[p,:,8]=1
                    label=overwrite if sc=='overwrite' else y
                    for mode in modes:
                        counts[mode][sc]+=int((forward(cell,head,xx,cue,mode).argmax(-1)==label).sum())
            results[str(d)]={m:{k:v/256 for k,v in w.items()} for m,w in counts.items()}
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    Cell=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    g=torch.Generator().manual_seed(a.seed+1000)
    bank=[batch(g,16,w,ds[i%len(ds)]) for w,ds in ((1,(0,1,2,4)),(4,(1,2,4,8)),(8,(2,4,8,12,16))) for i in range(80)]
    assert sum(16*len(x) for x,y in bank)==38272
    torch.manual_seed(a.seed);cell,head=Cell(True),nn.Linear(32,8)
    logits(cell,head,torch.zeros(2,1,10))
    params=list(cell.parameters())+list(head.parameters())
    opt=torch.optim.AdamW(params,lr=.002)
    t0=time.perf_counter()
    for x,y in bank:
        opt.zero_grad(); loss=nn.functional.cross_entropy(logits(cell,head,x),y)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
    t1=time.perf_counter()
    cell.eval();head.eval()
    x,y=bank[0]
    with torch.no_grad(): assert torch.equal(logits(cell,head,x),forward(cell,head,x,x[:,:,8].argmax(0),'full'))
    s=test(cell,head,a.seed,(4,8))
    out=dict(seed=a.seed,short=s,long=evaluate(cell,head,a.seed),params=sum(p.numel() for p in params),updates=240,train_seconds=t1-t0)
    with a.out.open('x') as f: json.dump(out,f)
if __name__=='__main__':main()
