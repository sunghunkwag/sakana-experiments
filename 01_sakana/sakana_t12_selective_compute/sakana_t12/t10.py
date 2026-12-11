import argparse,json,subprocess
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build, Reader
from t9 import CODE, oracle
from hybrid import load_upstream, make_hybrid, blob_sha

def batch(g,n,k,shift=False):
    T=24; u=2 if shift else 1; b=torch.arange(n)[:,None]
    keys=torch.rand((n,8),generator=g).argsort(dim=1)[:,:k]
    vals=torch.randint(8,(n,k),generator=g); gold=vals.clone()
    idx=torch.rand((n,k),generator=g).argsort(dim=1)[:,:u]
    upd=(vals.gather(1,idx)+torch.randint(1,8,(n,u),generator=g))%8
    gold.scatter_(1,idx,upd)
    ak=torch.cat((keys,keys.gather(1,idx)),dim=1); av=torch.cat((vals,upd),dim=1)
    times=torch.rand((n,18),generator=g).argsort(dim=1)[:,:k+u].add(1)
    f=times[:,:k].clone(); t2=times[:,k:].clone(); t1=f.gather(1,idx)
    f.scatter_(1,idx,torch.minimum(t1,t2));times=torch.cat((f,torch.maximum(t1,t2)),dim=1)
    x=torch.zeros(n,T,17)
    x[:,:,:8]=F.one_hot(torch.randint(8,(n,T),generator=g),8).float()*(.8 if shift else .4)*(torch.rand((n,T,1),generator=g)<.27)
    x[b,times,:8]=F.one_hot(av,8).float()
    x[b,times,8:16]=F.one_hot(ak,8).float();x[b,times,16]=1.
    final=times[:,:k].clone().scatter_(1,idx,times[:,k:])
    rank=final.argsort(dim=1,descending=True).argsort(dim=1)
    changed=torch.zeros((n,k),dtype=torch.bool).scatter_(1,idx,True)
    assert torch.equal(oracle(x,keys),gold)
    assert torch.equal(gold!=vals,changed)
    return x,keys,gold,vals,changed,rank

def step(m,v,q,arm):
    z=CODE[q]; outer=lambda a,b: a[:,:,None]*b[:,None,:]
    if arm=='global':return .8*m+outer(z,v)
    if arm=='add':return m+outer(z,v)
    r=CODE[q^1] if arm=='sham' else z
    est=(r[:,None,:]@m).squeeze(1)
    return m+outer(z,v)-outer(r,est)

def fixed(x,keys,arm,diag=False):
    n=len(x); m=torch.zeros(n,4,8)
    truth=torch.full((n,8),-1,dtype=torch.long); allkeys=torch.arange(8)[None,:]
    denom=flips=prior=rel=0
    for v in x.unbind(1):
        write=v[:,16].bool()
        key=v[:,8:16].argmax(-1)
        if diag:
            before=(CODE@m).argmax(-1)
            overwrite=write & (truth.gather(1,key[:,None]).squeeze(1)>=0)
            others=(truth>=0)&(allkeys!=key[:,None])&overwrite[:,None]
        m=torch.where(write[:,None,None],step(m,v[:,:8],key,arm),m)
        if diag:
            after=(CODE@m).argmax(-1)
            prev=(before==truth)&others
            new=(after==truth)
            denom+=int(others.sum());flips+=int((prev&~new).sum())
            prior+=int(prev.sum());rel+=int((~prev&others&new).sum())
            truth=torch.where((allkeys==key[:,None])&write[:,None],v[:,:8].argmax(-1)[:,None],truth)
    return 4*(CODE[keys]@m),[denom,flips,prior,rel]

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=a.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    g=torch.Generator().manual_seed(a.seed+28000); count=2 if a.smoke else 280
    train=[batch(g,32,2+i%2) for i in range(count)]
    fit={}
    for arm in ('delta','global'):
        torch.manual_seed(a.seed);c,h=C(),Reader();c.encode(train[0][0][:1,:3])
        nn.init.zeros_(h.out[-1].weight);nn.init.zeros_(h.out[-1].bias)
        ps=list(c.parameters())+list(h.parameters());opt=torch.optim.AdamW(ps,lr=.003)
        for x,k,y,*_ in train:
            opt.zero_grad(); p=fixed(x,k,arm)[0]+h(c.encode(x),k,'route')
            loss=F.cross_entropy(p.reshape(-1,8),y.flatten())
            assert bool(torch.isfinite(loss))
            loss.backward();torch.nn.utils.clip_grad_norm_(ps,1);opt.step()
        fit[arm]=(c.eval(),h.eval())
    raw={}
    with torch.no_grad():
      for load in (3,4,5):
        x,k,y,o,u,age=batch(torch.Generator().manual_seed(109707+103*a.seed+load),16 if a.smoke else 768,load,load>3)
        view={'key':k.tolist(),'gold':y.tolist(),'old':o.tolist(),'updated':u.tolist(),'age':age.tolist(),'pred':{a:[] for a in ('delta','global','sham','add','delta_neural','global_neural','oracle')},'flip_counts':{}}
        for ix in torch.arange(len(x)).split(64):
            xx,kk=x[ix],k[ix]
            for arm in ('delta','global','sham','add'):
                p,n=fixed(xx,kk,arm,True)
                view['pred'][arm].extend(p.argmax(-1).tolist())
                row=view['flip_counts'].setdefault(arm,[0]*4)
                for i in range(4):row[i]+=n[i]
                if arm in fit:
                    c,h=fit[arm]
                    view['pred'][arm+'_neural'].extend((p+h(c.encode(xx),kk,'route')).argmax(-1).tolist())
            view['pred']['oracle'].extend(oracle(xx,kk).tolist())
        raw[str(load)]=view
    with a.out.open('x') as f:json.dump(dict(seed=a.seed,params=sum(p.numel() for mod in fit['delta'] for p in mod.parameters()),updates=count,tokens=count*32*24,torch=torch.__version__,raw=raw),f,separators=(',',':'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');main(p.parse_args())
