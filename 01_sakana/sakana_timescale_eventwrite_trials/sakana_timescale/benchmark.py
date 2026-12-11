"""Exploratory factorial delayed-recall test. Not an upstream reproduction."""
import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from hybrid import load_upstream, make_hybrid

def batch(g, n, delay, vocab=8):
    y=torch.randint(vocab,(n,),generator=g)
    x=torch.zeros(delay+2,n,vocab+2)
    x[0,:,:vocab]=nn.functional.one_hot(y,vocab).float(); x[0,:,vocab]=1
    x[-1,:,vocab+1]=1
    return x,y

def forward(cell,head,x):
    state=cell.initialize_state()
    for inp in x: out,state=cell(inp,state)
    return head(out)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=150); p.add_argument('--seeds',type=int,nargs='+',default=[11,23,37]); p.add_argument('--width',type=int,default=16); p.add_argument('--output',type=Path,default=Path('results.jsonl')); args=p.parse_args()
    torch.set_num_threads(1)
    Hybrid=make_hybrid(*load_upstream('upstream/cmm','upstream/plastic'))
    with args.output.open('x') as f:
        for seed in args.seeds:
            for ltm,plastic in [(False,False),(True,False),(False,True),(True,True)]:
                torch.manual_seed(seed); g=torch.Generator().manual_seed(seed+1000)
                cell=Hybrid(10,args.width,4,use_ltm=ltm,use_plastic=plastic); head=nn.Linear(args.width,8)
                forward(cell,head,torch.zeros(2,1,10)) # materialize lazy weights
                params=list(cell.parameters())+list(head.parameters()); opt=torch.optim.AdamW(params,lr=0.002)
                start=time.perf_counter()
                for step in range(args.steps):
                    delay=4+step%5; x,y=batch(g,16,delay)
                    opt.zero_grad(); loss=nn.functional.cross_entropy(forward(cell,head,x),y); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
                train_seconds=time.perf_counter()-start
                cell.eval(); head.eval(); acc={}
                with torch.no_grad():
                    for delay in (4,16,32):
                        tg=torch.Generator().manual_seed(seed+10000+delay)
                        correct=0
                        for _ in range(8):
                            x,y=batch(tg,32,delay); correct+=int((forward(cell,head,x).argmax(-1)==y).sum())
                        acc[str(delay)]=correct/256
                row=dict(seed=seed,ltm=ltm,plastic=plastic,parameters=sum(v.numel() for v in params),train_seconds=train_seconds,steps=args.steps,accuracy=acc)
                f.write(json.dumps(row)+'\n'); f.flush(); print(row,flush=True)
if __name__=='__main__': main()
