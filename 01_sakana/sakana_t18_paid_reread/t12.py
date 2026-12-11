import argparse,json,subprocess,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build
from t11 import generate,coeffs,last,search,input_for,linear
from hybrid import load_upstream,make_hybrid,blob_sha

def packed(m,grid):
    z=(m/grid+.5).floor()
    assert bool((z.abs()<128).all())
    return z.to(torch.int8).float()*grid

def feats(a,m,t,grid,rail):
    gram=a@a.transpose(1,2)+.02*torch.eye(4)
    rec=a.transpose(1,2)@torch.linalg.solve(gram,m)
    fast=rec.argmax(-1)
    tv=rec.gather(1,t[:,:,None].expand(-1,-1,8)).topk(2,dim=-1).values
    margin=tv[:,:,0]-tv[:,:,1]
    resid=(m-a@F.one_hot(fast,8).float()).square().mean((1,2))
    e=torch.linalg.eigvalsh(gram)
    one=torch.ones_like(resid)
    a0=a.square().sum(1)
    z=torch.stack([margin.amin(1),margin.mean(1),margin.amax(1),resid,(a@rec-m).square().mean((1,2)),
        e[:,0],e[:,-1],m.square().mean((1,2)),a0.amin(1),a0.mean(1),one*t.shape[1]/5,one*grid,one*(rail=='delta')],dim=1)
    return fast.gather(1,t),z

def select(score):
    return score.reshape(-1,40).argsort(dim=-1,descending=True,stable=True)[:,:8]+40*torch.arange(len(score)//40)[:,None]

def sysread(c,l,m,history):
    return l(c.encode(input_for(m,history)).flatten(1)).flatten()

def create(g,n,k,rail,grid):
    m,h,q,y,_=generate(g,n,k,k>3,rail)
    return packed(m,grid),h,q,y

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=a.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    torch.manual_seed(a.seed); model=nn.Sequential(nn.Linear(13,24),nn.Tanh(),nn.Linear(24,1))
    c=C();l=nn.Linear(64,1);c.encode(torch.zeros(1,3,17))
    ps=list(c.parameters())+list(l.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.004);optc=torch.optim.AdamW(ps,lr=.003)
    g=torch.Generator().manual_seed(a.seed+88677)
    cases=[]
    for i in range(2 if a.smoke else 160):
        k=3+i%2;rail=('global','delta')[(i//2)%2];grid=(.125,.25)[(i//4)%2]
        m,h,q,y=create(g,32,k,rail,grid);t=last(h,q);a0=coeffs(h,rail)
        p,z=feats(a0,m,t,grid,rail)
        ref=search(a0,m,h).gather(1,t)
        yb=(ref==y).all(1).float()-(p==y).all(1).float()
        cases.append((m,h,z,yb))
    zz=torch.cat([row[2] for row in cases]); mu=zz.mean(0);sd=zz.std(0).clamp_min(.0001)
    for m,h,z,yb in cases:
        opt.zero_grad(); loss=F.mse_loss(model((z-mu)/sd).flatten(),yb)
        assert bool(torch.isfinite(loss));loss.backward();opt.step()
        optc.zero_grad();loss=F.mse_loss(sysread(c,l,m,h),yb)
        assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(ps,1);optc.step()
    model.eval();c.eval();l.eval()
    results={};timing={}; 
    with torch.no_grad():
      for ir,rail in enumerate(('global','delta')):
       for k in (4,5):
        for j,grid in enumerate((.25,.50)):
            tag=f'{rail}/{k}/{grid}'
            m,h,q,y=create(torch.Generator().manual_seed(a.seed*971+k*17+149000),40 if a.smoke else 320,k,rail,grid)
            t=last(h,q);a0=coeffs(h,rail)
            fast,z=feats(a0,m,t,grid,rail)
            slow=search(a0,m,h).gather(1,t)
            f=(fast==y).all(1);s=(slow==y).all(1)
            b=s.int()-f.int()
            scored={'margin':-z[:,0],'residual':z[:,3],'learned':model((z-mu)/sd).flatten(),'cmm':sysread(c,l,m,h),'oracle':b}
            chosen={key:select(v).flatten() for key,v in scored.items()}
            rng=torch.Generator().manual_seed(a.seed*17+k*17+j+ir*7)
            randoms=[select(torch.rand(len(m),generator=rng)).flatten().tolist() for _ in range(16)]
            # End-to-end timing of each policy for the first block, not the offline all-slow counterfactual.
            times={}
            for mode in ('fast','slow','learned','cmm','margin','residual','random'):
                start=time.perf_counter()
                for rep in range(3):
                    mm,hh,tt=m[:40],h[:40],t[:40]
                    aa=coeffs(hh,rail)
                    if mode!='slow':
                        if mode in ('margin','residual','learned'):fp,z0=feats(aa,mm,tt,grid,rail)
                        else: fp=linear(aa,mm).gather(1,tt)
                        assert torch.equal(fp,fast[:40])
                    if mode=='fast':continue
                    if mode=='slow': ix=torch.arange(40)
                    if mode=='margin':ix=select(-z0[:,0]).flatten()
                    if mode=='residual':ix=select(z0[:,3]).flatten()
                    if mode=='learned':ix=select(model((z0-mu)/sd).flatten()).flatten()
                    if mode=='cmm':ix=select(sysread(c,l,mm,hh)).flatten()
                    if mode=='random':ix=torch.tensor(randoms[0][:8])
                    direct=search(aa[ix],mm[ix],hh[ix]).gather(1,tt[ix])
                    assert torch.equal(direct,slow[ix])
                times[mode]=(time.perf_counter()-start)/120
            timing[tag]=times
            results[tag]=dict(fast=f.tolist(),slow=s.tolist(),benefit=b.tolist(),select={key:ix.tolist() for key,ix in chosen.items()},random=randoms,slow_calls_per_block=8)
    with a.out.open('x') as out:json.dump(dict(seed=a.seed,steps=len(cases),mlp_params=sum(x.numel() for x in model.parameters()),cmm_params=sum(x.numel() for x in ps),raw=results),out,separators=(',',':'))
    if a.timing:
        with a.timing.open('x') as out:json.dump(timing,out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--timing',type=Path);p.add_argument('--smoke',action='store_true');main(p.parse_args())
