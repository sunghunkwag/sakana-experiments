import argparse,json,subprocess
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build,Reader
from t9 import CODE
from t10 import batch
from t11 import input_for,last
from t12 import packed
from hybrid import load_upstream, make_hybrid, blob_sha
ORTHO=torch.cat((torch.eye(4),torch.tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]).float()/2),dim=0)

def draw(g,n,k,shift):
    x,q,y,old,u,_=batch(g,n,k,shift)
    e=x[x[:,:,16].bool()].reshape(n,k+(2 if shift else 1),17)
    h=e[:,:,8:16].argmax(-1);v=e[:,:,:8];t=last(h,q)
    assert torch.equal(v.argmax(-1).gather(1,t),y)
    return h,v,q,t,y,old,u

def coeff(code,h,rail):
    n,l=h.shape
    a=torch.zeros(n,4,l)
    eye=torch.eye(l)
    for j in range(l):
        z=code[h[:,j]]
        a=.8*a if rail=='global' else a-z[:,:,None]*(z[:,None,:]@a)
        a=a+z[:,:,None]*eye[j][None,None,:]
    return a

def observe(code,h,v,rail,grid,ste=False):
    a=coeff(code,h,rail);m=a@v
    b=packed(m,grid)
    if ste: b=m+(b-m).detach()
    return a,b

def read(a,m,t):
    v=a.transpose(1,2)@torch.linalg.solve(a@a.transpose(1,2)+.02*torch.eye(4),m)
    return v.gather(1,t[:,:,None].expand(-1,-1,8))

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=a.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    seed=a.seed;torch.manual_seed(seed)
    init=CODE+.06*torch.randn(8,4)
    tr=nn.Parameter(init.clone());geo=nn.Parameter(init.clone())
    opt=torch.optim.Adam([tr],lr=.012);optg=torch.optim.Adam([geo],lr=.012)
    rng=torch.Generator().manual_seed(seed+43000)
    mask=~torch.eye(8,dtype=torch.bool)
    for i in range(2 if a.smoke else 240):
        k=3+i%2;rail=('global','delta')[(i//2)%2];grid=(.125,.25)[(i//4)%2]
        h,v,q,t,y,_,_=draw(rng,32,k,k==4)
        opt.zero_grad();co=F.normalize(tr,dim=-1)
        X,M=observe(co,h,v,rail,grid,True)
        p=read(X,M,t)
        l=F.cross_entropy(8*p.reshape(-1,8),y.flatten())
        assert bool(torch.isfinite(l));l.backward();opt.step()
        optg.zero_grad();co=F.normalize(geo,dim=-1);dots=(co@co.T)[mask].abs()
        l=torch.logsumexp(16*dots,dim=0)/16;l.backward();optg.step()
    learned=F.normalize(tr.detach(),dim=-1);geom=F.normalize(geo.detach(),dim=-1)
    torch.manual_seed(seed+2);c,head=C(),Reader();c.encode(torch.zeros(1,3,17))
    ps=list(c.parameters())+list(head.parameters());optn=torch.optim.AdamW(ps,lr=.003)
    for i in range(2 if a.smoke else 160):
        k=3+i%2;rail=('global','delta')[(i//2)%2];grid=(.125,.25)[(i//4)%2]
        h,v,q,t,y,_,_=draw(rng,32,k,k==4);_,m=observe(learned,h,v,rail,grid)
        optn.zero_grad();p=head(c.encode(input_for(m,h)),q,'route')
        l=F.cross_entropy(p.reshape(-1,8),y.flatten())
        assert bool(torch.isfinite(l));l.backward();torch.nn.utils.clip_grad_norm_(ps,1.);optn.step()
    c.eval();head.eval()
    arms={'learned':learned,'signed':CODE,'orthogonal':ORTHO,'geometry':geom}
    raw={}
    with torch.no_grad():
      for rail in ('global','delta'):
       for k in (4,5):
        h,v,q,t,y,old,u=draw(torch.Generator().manual_seed(seed*53+240917+k),16 if a.smoke else 512,k,True)
        for grid in (.25,.5):
            scores={}
            for arm,co in arms.items():
                A,M=observe(co,h,v,rail,grid)
                scores[arm]=read(A,M,t).argmax(-1).tolist()
                if arm=='learned':
                    wrong=coeff(co.roll(1,0),h,rail)
                    scores['wrong_table']=read(wrong,M,t).argmax(-1).tolist()
                    scores['neural']=torch.cat([head(c.encode(input_for(M[j],h[j])),q[j],'route').argmax(-1)
                      for j in torch.arange(len(h)).split(64)]).tolist()
            raw[f'{rail}/{k}/{grid}']={'gold':y.tolist(),'updated':u.tolist(),'old':old.tolist(),'pred':scores}
    geom_score={b:dict(frame=x.tolist(),max_abs=float((x@x.T)[mask].abs().max()),mean_abs=float((x@x.T)[mask].abs().mean())) for b,x in arms.items()}
    with a.out.open('x') as f:json.dump(dict(seed=seed,neural_params=sum(p.numel() for p in ps),frames=geom_score,raw=raw),f,separators=(',',':'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int);p.add_argument('--upstream',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--smoke',action='store_true');main(p.parse_args())
