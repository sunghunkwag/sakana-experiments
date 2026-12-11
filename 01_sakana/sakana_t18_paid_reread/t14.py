import argparse,itertools,json,subprocess,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build,Reader
from t9 import CODE
from t11 import input_for
from t12 import packed
from t13 import draw,coeff
from hybrid import blob_sha,load_upstream,make_hybrid
MOD=251
TAB=torch.randint(MOD,(7,8,8),generator=torch.Generator().manual_seed(905402))
CELLS=torch.tensor([0,5,10,15,18,21,24,31])

def digest(h,v):
    return TAB[torch.arange(h.shape[-1]),h,v].sum(-1)%MOD

def retained(a,v,grid):
    raw=a@v
    m=packed(raw,grid)
    bits=raw.flatten(1)[:,CELLS]>=m.flatten(1)[:,CELLS]
    ref=m.clone()
    ref.flatten(1)[:,CELLS]+=(2*bits.float()-1)*grid/4
    return m,ref,bits

def symbol_bits(d):
    return ((d[:,None]>>torch.arange(8))&1).float()

def inp(m,h,bits):
    x=input_for(m,h)
    x=torch.cat((x,torch.zeros(len(x),1,17)),dim=1)
    x[:,-1,:8]=bits.float();x[:,-1,16]=1.
    return x

def proposal(a,m,h):
    n,l=h.shape
    ridge=(a.transpose(1,2)@torch.linalg.solve(a@a.transpose(1,2)+.02*torch.eye(4),m)).argmax(-1)
    init=torch.stack([ridge,(CODE[h]@m).argmax(-1),torch.zeros_like(h),torch.ones_like(h)],dim=1)
    z=F.one_hot(init,8).float(); at=a[:,None]
    r=m[:,None]-at@z
    for _ in range(4):
        for i in reversed(range(l)):
            c=at[:,:,:,i:i+1]
            r=r+c*z[:,:,i:i+1]
            z[:,:,i]=F.one_hot((c.transpose(2,3)@r).squeeze(2).argmax(-1),8).float()
            r=r-c*z[:,:,i:i+1]
    s=z.argmax(-1)
    exp=s[:,:,None,:].expand(n,4,l*8,l).clone()
    i=torch.arange(l).repeat_interleave(8)
    exp.scatter_(-1,i[None,None,:,None].expand(n,4,-1,1),torch.arange(8).repeat(l)[None,None,:,None].expand(n,4,-1,1))
    return torch.cat((s,exp.reshape(n,-1,l)),dim=1)

def evaluate(a,m,ref,h,t,y,hw,dig):
    n=len(m); candidates=proposal(a,m,h)
    recon=a[:,None]@F.one_hot(candidates,8).float()
    err=(recon-m[:,None]).square().sum((-1,-2))
    er2=(recon-ref[:,None]).square().sum((-1,-2))
    test=digest(h[:,None],candidates)
    exact=test==dig[:,None]; wrong=test==((dig+1)%MOD)[:,None]
    base=err.argmin(-1)
    def match(b):
        return torch.where(b.any(-1),err.masked_fill(~b,float('inf')).argmin(-1),base)
    def decode(i):
        return candidates[torch.arange(n),i].gather(1,t)
    fin=candidates.gather(2,t[:,None,:].expand(-1,candidates.shape[1],-1))
    good=(fin==y[:,None]).all(-1)
    return dict(base=decode(base),checksum=decode(match(exact)),wrong=decode(match(wrong)),refine=decode(er2.argmin(-1))),dict(covered=good.any(-1),match=exact.any(-1),covered_match=(exact&good).any(-1),full_history=(candidates==hw[:,None]).all(-1).any(-1))

def audit():
    out={}
    h=torch.tensor([[0,1,0]])
    for a,old_only in [('overlap',False),('identical',True)]:
        for role in ('none','digest'):
            counts=defaultdict(Counter)
            for old,new,b in itertools.product(range(8),repeat=3):
                if old==new:continue
                x=torch.zeros(2,8)
                x[0,new]=1.
                if not old_only:x[1,b]+=.6;x[1,old]-=.48
                q=(x/.5+.5).floor().to(torch.int8).numpy().tobytes()
                d=int(digest(h,torch.tensor([[old,b,new]])))
                if role=='digest':q+=bytes([d])
                counts[q][new,b]+=1
            out[f'{a}/{role}']=[sum(max(c.values()) for c in counts.values()),len(counts),448]
    return out

def main(arg):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=arg.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(arg.upstream/'cmm',arg.upstream/'plastic')))
    fits={}; seed=arg.seed
    for name in ('cmm_digest','cmm_precision'):
        torch.manual_seed(seed); c,read=C(),Reader();c.encode(torch.zeros(1,3,17))
        ps=list(c.parameters())+list(read.parameters());op=torch.optim.AdamW(ps,lr=.003)
        g=torch.Generator().manual_seed(seed+48000)
        for i in range(2 if arg.smoke else 120):
            k=3+i%2;rail=('global','delta')[(i//2)%2];grid=(.125,.25)[(i//4)%2]
            h,v,q,t,y,_,_=draw(g,32,k,k==4)
            a=coeff(CODE,h,rail);m,ref,bits=retained(a,v,grid)
            side=symbol_bits(digest(h,v.argmax(-1))) if name=='cmm_digest' else bits
            op.zero_grad();z=read(c.encode(inp(m,h,side)),q,'route')
            loss=F.cross_entropy(z.reshape(-1,8),y.flatten())
            assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(ps,1.);op.step()
        fits[name]=(c.eval(),read.eval())
    raw={};timing={}
    with torch.no_grad():
     for k in (4,5):
      h,v,q,t,y,_,update=draw(torch.Generator().manual_seed(seed*19+582001+k),16 if arg.smoke else 384,k,True)
      hw=v.argmax(-1);dig=digest(h,hw)
      for rail,grid in itertools.product(('global','delta'),(.25,.50)):
        tag=f'{rail}/{k}/{grid}'; a=coeff(CODE,h,rail);m,ref,bits=retained(a,v,grid)
        d={'gold':y.tolist(),'updated':update.tolist(),'pred':{},'diag':{}}
        dt=0
        for j in torch.arange(len(y)).split(32):
            tic=time.perf_counter()
            preds,flags=evaluate(a[j],m[j],ref[j],h[j],t[j],y[j],hw[j],dig[j])
            dt+=time.perf_counter()-tic
            for mode,(c,read) in fits.items():
                side=symbol_bits(dig[j]) if mode=='cmm_digest' else bits[j]
                preds[mode]=read(c.encode(inp(m[j],h[j],side)),q[j],'route').argmax(-1)
            for mode,x in preds.items():d['pred'].setdefault(mode,[]).extend(x.tolist())
            for mode,x in flags.items():d['diag'].setdefault(mode,[]).extend(x.tolist())
        raw[tag]=d;timing[tag]=dt/len(y)
    with arg.out.open('x') as f:json.dump(dict(seed=seed,params=sum(x.numel() for x in ps),audit=audit(),raw=raw),f,separators=(',',':'))
    if arg.timing:
        with arg.timing.open('x') as f:json.dump(timing,f)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--timing',type=Path);p.add_argument('--smoke',action='store_true');main(p.parse_args())
