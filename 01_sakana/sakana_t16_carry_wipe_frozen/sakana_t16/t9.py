import argparse,json,subprocess
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build, Reader
from hybrid import load_upstream, make_hybrid, blob_sha

def data(g,n,k,shift=False):
    T=24; u=2 if shift else 1; b=torch.arange(n)[:,None]
    keys=torch.rand((n,8),generator=g).argsort(dim=1)[:,:k]
    vals=torch.randint(8,(n,k),generator=g); gold=vals.clone()
    overwrite=torch.rand((n,k),generator=g).argsort(dim=1)[:,:u]; old=vals.gather(1,overwrite)
    upd=(old+torch.randint(1,8,(n,u),generator=g))%8
    gold.scatter_(1,overwrite,upd)
    ak=torch.cat((keys,keys.gather(1,overwrite)),dim=1)
    av=torch.cat((vals,upd),dim=1)
    # First-write permutation is random (keys order), with overwrites occurring after all first writes.
    times=torch.rand((n,16),generator=g).argsort(dim=1)[:,:k+u].sort(dim=1).values+1
    x=torch.zeros(n,T,17)
    x[:,:,:8]=F.one_hot(torch.randint(8,(n,T),generator=g),8).float()*(.8 if shift else .4)*(torch.rand((n,T,1),generator=g)<.27)
    x[b,times,:8]=F.one_hot(av,8).float()
    x[b,times,8:16]=F.one_hot(ak,8).float()
    x[b,times,16]=1.
    overwritten=torch.zeros((n,k),dtype=torch.bool).scatter_(1,overwrite,True)
    mask=torch.randint(1,8,(n,1),generator=g)
    return x,keys,gold,vals,overwritten,mask

CODE=torch.tensor([[1., *[1. if i&(1<<j) else -1. for j in range(3)]] for i in range(8)])/2

def fixed(x,q,xor,arm):
    T=x.shape[1]; marked=x[:,:,16].bool()
    tail=marked.flip(1).cumsum(1).flip(1)-marked.long()
    scale=.8**tail*marked
    v=x[:,:,:8]
    a=x[:,:,8:16].argmax(-1)
    if arm=='unbound': a=torch.zeros_like(a);q=torch.zeros_like(q)
    if arm=='scrambled': a=a^xor
    rail=(CODE[a]*scale[:,:,None]).transpose(1,2)@v
    return 4*(CODE[q]@rail)

def oracle(x,q):
    written=x[:,:,16].bool()
    keys=x[:,:,8:16].argmax(-1)
    v=x[:,:,:8].argmax(-1)
    t=torch.arange(x.shape[1])[None,None,:]
    i=torch.where(written[:,None,:] & (keys[:,None,:]==q[:,:,None]),t,-1).amax(-1)
    assert bool((i>=0).all())
    return v.gather(1,i)

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=a.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    g=torch.Generator().manual_seed(a.seed+19000)
    steps=2 if a.smoke else 320
    train=[data(g,32,2+i%2) for i in range(steps)]
    for x,k,y,old,seen,xor in train:
        assert torch.equal(oracle(x,k),y)
        assert torch.equal(y!=old,seen)
    fit={}
    for arm in ['bound','unbound','scrambled']:
        torch.manual_seed(a.seed); c,h=C(),Reader()
        c.encode(train[0][0][:1,:3]);nn.init.zeros_(h.out[-1].weight);nn.init.zeros_(h.out[-1].bias)
        ps=list(c.parameters())+list(h.parameters())
        opt=torch.optim.AdamW(ps,lr=.003)
        for x,k,y,old,seen,xor in train:
            opt.zero_grad()
            score=fixed(x,k,xor,arm)+h(c.encode(x),k,'route')
            l=F.cross_entropy(score.reshape(-1,8),y.flatten())
            assert bool(torch.isfinite(l))
            l.backward();torch.nn.utils.clip_grad_norm_(ps,1.);opt.step()
        fit[arm]=(c.eval(),h.eval())
    raw={}
    with torch.no_grad():
        for load in (3,4,5):
            x,k,y,o,u,s=data(torch.Generator().manual_seed(781709+load),16 if a.smoke else 512,load,load>3)
            assert torch.equal(oracle(x,k),y)
            assert torch.equal(y!=o,u)
            d={'keys':k.tolist(),'gold':y.tolist(),'old':o.tolist(),'changed':u.tolist(),'pred':{m:[] for m in ('bound','unbound','scrambled','same_weight_scrambled','fixed','fixed_unbound','last','oracle')}}
            for idx in torch.arange(len(x)).split(64):
                xx,kk,ss=x[idx],k[idx],s[idx]
                for arm,(c,h) in fit.items():
                    p=h(c.encode(xx),kk,'route')
                    d['pred'][arm].extend((p+fixed(xx,kk,ss,arm)).argmax(-1).tolist())
                    if arm=='bound':d['pred']['same_weight_scrambled'].extend((p+fixed(xx,kk,ss,'scrambled')).argmax(-1).tolist())
                d['pred']['fixed'].extend(fixed(xx,kk,ss,'bound').argmax(-1).tolist())
                d['pred']['fixed_unbound'].extend(fixed(xx,kk,ss,'unbound').argmax(-1).tolist())
                i=torch.where(xx[:,:,16].bool(),torch.arange(xx.shape[1]),-1).amax(-1)
                d['pred']['last'].extend(xx[torch.arange(len(idx)),i,:8].argmax(-1)[:,None].expand_as(kk).tolist())
                d['pred']['oracle'].extend(oracle(xx,kk).tolist())
            raw[str(load)]=d
    with a.out.open('x') as f:json.dump(dict(seed=a.seed,params=sum(p.numel() for mod in fit['bound'] for p in mod.parameters()),updates=steps,training_input_positions=steps*32*24,torch=torch.__version__,raw=raw),f,separators=(',',':'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
