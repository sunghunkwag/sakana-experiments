import argparse,json,subprocess,time,itertools
from pathlib import Path
from collections import Counter,defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build,Reader
from t9 import CODE
from t10 import batch,step
from hybrid import load_upstream,make_hybrid,blob_sha

def generate(g,n,k,shift,rail):
    x,q,y,old,u,age=batch(g,n,k,shift)
    mask=x[:,:,16].bool(); nwrite=k+(2 if shift else 1)
    assert bool((mask.sum(1)==nwrite).all())
    e=x[mask].reshape(n,nwrite,17)
    h=e[:,:,8:16].argmax(-1); v=e[:,:,:8]
    m=torch.zeros(n,4,8)
    for j in range(nwrite): m=step(m,v[:,j],h[:,j],rail)
    coeff=coeffs(h,rail)
    assert torch.allclose(coeff@v,m,atol=1e-6,rtol=1e-6)
    assert torch.equal(v.argmax(-1).gather(1,last(h,q)),y)
    return m,h,q,y,u

def coeffs(h,rail):
    n,l=h.shape
    a=torch.zeros(n,4,l)
    for j in range(l):
        z=CODE[h[:,j]]
        if rail=='global':a=.8*a
        else:a=a-z[:,:,None]*(z[:,None,:]@a)
        a[:,:,j]+=z
    return a

def last(h,q):
    return torch.where(h[:,None,:]==q[:,:,None],torch.arange(h.shape[1]),-1).amax(-1)

def quant(m,low):
    if not low:return m
    raw=(4*m+.5).floor()
    assert bool((raw.abs()<128).all())
    return raw.to(torch.int8).float()*.25

def linear(a,m):
    return (a.transpose(1,2)@torch.linalg.solve(a@a.transpose(1,2)+.02*torch.eye(4),m)).argmax(-1)

def search(a,m,h):
    n,l=h.shape
    init=torch.stack([linear(a,m),(CODE[h]@m).argmax(-1),torch.zeros_like(h),torch.ones_like(h)],dim=1)
    z=F.one_hot(init,8).float(); at=a[:,None]
    r=m[:,None]-at@z
    for _ in range(4):
        for i in reversed(range(l)):
            c=at[:,:,:,i:i+1]
            r=r+c*z[:,:,i:i+1]
            z[:,:,i]=F.one_hot((c.transpose(2,3)@r).squeeze(2).argmax(-1),8).float()
            r=r-c*z[:,:,i:i+1]
    err=r.square().sum((-1,-2))
    ix=err.argmin(1)
    return z[torch.arange(n),ix].argmax(-1)

def input_for(m,h):
    n,l=h.shape
    o=torch.zeros(n,4+l,17)
    o[:,:4,:8]=m
    o[:,:4,8:12]=torch.eye(4)
    o[:,4:,8:16]=F.one_hot(h,8)
    o[:,4:,0]=.25
    o[:,:,16]=1
    return o

def audit():
    out={}
    for rail,same,low in itertools.product(('global','delta'),(False,True),(False,True)):
        ans=defaultdict(Counter); both=0
        code=torch.tensor([[1.,0.],[1.,0.] if same else [.8,.6]])
        vals=torch.tensor([(a,b,c) for a,b,c in itertools.product(range(8),repeat=3) if a!=c])
        m=torch.zeros(len(vals),2,8)
        for j,key in enumerate((0,1,0)):
            z=code[key];v=F.one_hot(vals[:,j],8).float()
            q=(m*z[None,:,None]).sum(dim=1)
            m=.8*m+z[None,:,None]*v[:,None,:] if rail=='global' else m+z[None,:,None]*(v-q)[:,None,:]
        # Round exact rational representation to remove summation-order effects in toy only,
        # then store the actual tested int8 grid, or canonical exact scale integer.
        scale=125 if rail=='global' else 25
        integers=(m*scale).round().to(torch.int32)
        visible=quant(integers.float()/scale,low)
        bytes_view=(visible*4).to(torch.int8) if low else integers
        proj_weights=torch.tensor([[5,0],[5,0] if same else [4,3]],dtype=torch.int32)
        pred=(proj_weights@bytes_view.to(torch.int32)).argmax(-1)
        for i,(a,b,c) in enumerate(vals.tolist()):
            ans[bytes_view[i].numpy().tobytes()][(c,b)]+=1
            both+=pred[i].tolist()==[c,b]
        out[f'{rail}/{same}/{low}']=[both,sum(max(v.values()) for v in ans.values()),len(ans),len(vals)]
    return out

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=a.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(a.upstream/'cmm',a.upstream/'plastic')))
    seed=a.seed; steps=2 if a.smoke else 200
    raw={}; elapsed={}
    for rail in ('global','delta'):
        torch.manual_seed(seed); c,h=C(),Reader()
        c.encode(torch.zeros(1,3,17))
        ps=list(c.parameters())+list(h.parameters())
        opt=torch.optim.AdamW(ps,lr=.003)
        g=torch.Generator().manual_seed(seed+33000)
        for i in range(steps):
            m,history,q,y,u=generate(g,32,2+i%2,False,rail)
            m=quant(m,i%4<2)
            opt.zero_grad(); logits=h(c.encode(input_for(m,history)),q,'route')
            loss=F.cross_entropy(logits.reshape(-1,8),y.flatten())
            assert bool(torch.isfinite(loss))
            loss.backward();torch.nn.utils.clip_grad_norm_(ps,1);opt.step()
        c.eval();h.eval()
        with torch.no_grad():
            for k in (3,4,5):
                full_m,hist,qq,yy,uu=generate(torch.Generator().manual_seed(380189+seed*13+k),16 if a.smoke else 384,k,k>3,rail)
                for low in (False,True):
                    label=f'{rail}/{k}/{int(low)}'
                    d=dict(gold=yy.tolist(),updated=uu.tolist(),pred={x:[] for x in ('joint','ridge','dot','sham','neural')})
                    elapsed[label]={x:0. for x in d['pred']}
                    for ii in torch.arange(len(yy)).split(64):
                        m=quant(full_m[ii],low); history=hist[ii];q=qq[ii]
                        t=last(history,q)
                        before=coeffs(history,rail)
                        used=(torch.arange(history.shape[1])[None,None,:]==t[:,:,None]).any(1)
                        other=q.gather(1,((history[:,:,None]==q[:,None,:]).long().argmax(-1)+1)%k)
                        alt=torch.where(used,history,other)
                        for mode in d['pred']:
                            start=time.perf_counter()
                            if mode=='joint':p=search(before,m,history).gather(1,t)
                            if mode=='ridge':p=linear(before,m).gather(1,t)
                            if mode=='dot':p=(CODE[q]@m).argmax(-1)
                            if mode=='sham':p=search(coeffs(alt,rail),m,alt).gather(1,t)
                            if mode=='neural':p=h(c.encode(input_for(m,history)),q,'route').argmax(-1)
                            elapsed[label][mode]+=time.perf_counter()-start
                            d['pred'][mode].extend(p.tolist())
                    raw[label]=d
    with a.out.open('x') as f:
        json.dump(dict(seed=seed,params=sum(p.numel() for p in ps),steps=steps,torch=torch.__version__,audit=audit(),raw=raw),f,separators=(',',':'))
    if a.timing:
        with a.timing.open('x') as f: json.dump(elapsed,f)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--timing',type=Path);p.add_argument('--smoke',action='store_true');main(p.parse_args())
