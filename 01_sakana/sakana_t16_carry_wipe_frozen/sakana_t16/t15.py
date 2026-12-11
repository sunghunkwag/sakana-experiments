import argparse,itertools,json,subprocess,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build
from t9 import CODE
from t11 import input_for
from t13 import draw,coeff
from t14 import digest,proposal,retained,MOD
from hybrid import blob_sha,load_upstream,make_hybrid

def setup(a,m,h,t,grid):
    n,l=h.shape
    p0=proposal(a,m,h)
    weights=8**torch.arange(l)
    ids=(p0*weights).sum(-1).sort(dim=-1,stable=True).values
    p=(ids[:,:,None]//weights)%8
    ok=torch.cat((torch.ones(n,1,dtype=torch.bool),ids[:,1:]!=ids[:,:-1]),1)
    dist=((a[:,None]@F.one_hot(p,8).float()-m[:,None]).square().sum((-1,-2))).masked_fill(~ok,torch.inf)
    bits=((p[:,:,:,None]>>torch.arange(3))&1).bool().flatten(2)
    final=p.gather(2,t[:,None,:].expand(-1,p.shape[1],-1))
    k=final.shape[2]
    tag=(final*8**torch.arange(k)).sum(-1)
    prob=(-dist/max(.04,2*grid*grid)).softmax(1)
    sc=[]
    for ans in (False,True):
        valid=(bits==ans)&ok[:,:,None]
        v,first=dist[:,:,None].masked_fill(~valid,torch.inf).min(1)
        chosen_tag=tag.gather(1,first)
        sc.append((prob[:,:,None]*valid*(tag[:,:,None]==chosen_tag[:,None,:])).sum(1))
    split=(prob[:,:,None]*bits).sum(1)
    return p,dist,bits,final,sc[0]+sc[1],-(split-.5).abs()

def query(oracle,question,l):
    # This is the only test-history accessor of the one-bit policy.
    assert question.ndim==1 and bool(((question>=0)&(question<3*l)).all())
    return ((oracle.gather(1,(question//3)[:,None]).flatten()>>(question%3))&1).bool()

def answer(st,question,oracle):
    p,dist,bits,final,*_=st
    ix=torch.arange(len(p))
    reply=query(oracle,question,p.shape[-1])
    valid=(bits[ix,:,question]==reply[:,None])&dist.isfinite()
    best=torch.where(valid.any(1),dist.masked_fill(~valid,torch.inf).argmin(1),dist.argmin(1))
    return final[ix,best],reply,valid.any(1)

def neural(c,head,m,h):
    return head(c.encode(input_for(m,h)).flatten(1))[:,:h.shape[1]*3]

def main(ar):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=ar.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(ar.upstream/'cmm',ar.upstream/'plastic')))
    seed=ar.seed;torch.manual_seed(seed);c,head=C(),nn.Linear(64,21);c.encode(torch.zeros(1,3,17))
    ps=list(c.parameters())+list(head.parameters());op=torch.optim.AdamW(ps,lr=.003)
    g=torch.Generator().manual_seed(seed+51000)
    steps=2 if ar.smoke else 100
    for i in range(steps):
        k=3+i%2;rail=('global','delta')[(i//2)%2];grid=(.125,.25)[(i//4)%2]
        h,v,q,t,y,_,_=draw(g,32,k,k==4)
        a=coeff(CODE,h,rail);m,*_=retained(a,v,grid)
        with torch.no_grad():sc=setup(a,m,h,t,grid)[4].argmax(-1)
        op.zero_grad();p=neural(c,head,m,h)
        loss=F.cross_entropy(p,sc)
        assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(ps,1.);op.step()
    c.eval();head.eval()
    raw={};timing={}
    with torch.no_grad():
      for k in (4,5):
        h,v,q,t,y,_,u=draw(torch.Generator().manual_seed(seed*41+788001+k),16 if ar.smoke else 320,k,True)
        # The private simulator uses the exact same visible event generation, then withholds values.
        hw=v.argmax(-1)
        for rail,grid in itertools.product(('global','delta'),(.25,.50)):
            tag=f'{rail}/{k}/{grid}';a=coeff(CODE,h,rail);m,*_=retained(a,v,grid);d={'gold':y.tolist(),'updated':u.tolist(),'pred':{},'probe':{},'covered':[]}
            times=[0.,0.]
            rng=torch.Generator().manual_seed(321919+seed*17+k)
            for j in torch.arange(len(y)).split(32):
                tic=time.perf_counter()
                st=setup(a[j],m[j],h[j],t[j],grid);p,dist,bits,final,utility,entropy=st
                n,l=h[j].shape;ix=torch.arange(n)
                ask={'utility':utility.argmax(-1),'entropy':entropy.argmax(-1),'latest':torch.full((n,),3*(l-1),dtype=torch.long)}
                times[0]+=time.perf_counter()-tic
                ask['cmm']=neural(c,head,m[j],h[j]).argmax(-1)
                for i in range(8):ask[f'random{i}']=torch.randint(3*l,(n,),generator=rng)
                base=dist.argmin(-1);pred={'none':final[ix,base]}
                # Question choice above is complete. The simulated log now replies one bit per arm.
                for name,option in ask.items():
                    start=time.perf_counter()
                    ans,val,valid=answer(st,option,hw[j])
                    if name=='utility':times[1]+=time.perf_counter()-start
                    pred[name]=ans;d['probe'].setdefault(name,[]).extend(torch.stack((option,val.long(),valid.long()),1).tolist())
                digest_match=digest(h[j,None],p)==digest(h[j],hw[j])[:,None]
                digest_match&=dist.isfinite()
                best=torch.where(digest_match.any(1),dist.masked_fill(~digest_match,torch.inf).argmin(1),base)
                pred['passive8']=final[ix,best]
                d['covered'].extend(((final==y[j,None]).all(-1)&dist.isfinite()).any(-1).tolist())
                for name,ans in pred.items():d['pred'].setdefault(name,[]).extend(ans.tolist())
            raw[tag]=d;timing[tag]=[q/len(y) for q in times]
    with ar.out.open('x') as f:json.dump(dict(seed=seed,params=sum(x.numel() for x in ps),steps=steps,raw=raw),f,separators=(',',':'))
    if ar.timing:
        with ar.timing.open('x') as f:json.dump(timing,f)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int);p.add_argument('--upstream',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--timing',type=Path);p.add_argument('--smoke',action='store_true');main(p.parse_args())
