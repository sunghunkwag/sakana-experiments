import argparse,itertools,json,math,subprocess,time
from pathlib import Path
import torch
from torch.nn import functional as F
from t16 import build,Reader,CODE,input_for,packed,coeff,draw,proposal,blob_sha,load_upstream,make_hybrid,acc
NAMES=('l2','l1','trim_row','trim_column','row_gain','column_gain','cmm_mix')
S=len(NAMES)
MODES=('context_carry','context_wipe','global_carry','context_frozen')
PAIRS=list(itertools.combinations(range(S),2))
def fixture(seed,i,split,n,lane,kind):
    d=torch.Generator().manual_seed(811307+seed*1726271+split*753109+i*33487+lane*5171)
    k=4+(i%2);rail=('global','delta')[(i//2)%2]
    h,v,q,t,y,_,_=draw(d,n,k,True);a=coeff(CODE,h,rail);m=a@v
    g=lambda *shape:torch.randn(shape,generator=d)
    u=lambda *shape:torch.rand(shape,generator=d)
    row=torch.randint(4,(n,),generator=d);col=torch.randint(8,(n,),generator=d);ii=torch.arange(n)
    m+=.08*g(n,4,8)
    if not split:
        if kind==0:m[ii,row,:]+=.9*g(n,8)
        if kind==1:m[ii,:,col]+=.9*g(n,4)
        if kind==2:m+=1.3*g(n,4,8)*(u(n,4,8)<.09)
    else:
        if kind==0:m[ii,row,:]+=.85*g(n,1)
        if kind==1:m[ii,row,:]*=.12+.34*u(n,1);m[ii,row,:]+=.18*g(n,8)
        if kind==2:
            m[ii,:,col]+=.75*g(n,1)
            m[ii,:,(col+3)%8]+=.4*g(n,4)
        if kind==3:m[ii,:,col]*=1.9+.8*u(n,1);m[ii,:,col]+=.22*g(n,4)
        if kind==4:m[ii,row,col]+=1.7*torch.where(u(n)>.5,1.,-1.)
        if kind==5:m+=1.05*g(n,4,8)*(u(n,4,8)<.12)
    return a,packed(m,(.25,.5)[(i//4)%2]),h,q,t,y
def outputs(c,head,rec):
    a,m,h,q,t,y=rec
    stock=(a.transpose(1,2)@torch.linalg.solve(a@a.transpose(1,2)+.02*torch.eye(4),m)).argmax(-1)
    z0=(a@F.one_hot(stock,8).float()-m).square()
    rr=z0.sum(-1);cc=z0.sum(-2)
    norm=z0.sum((-1,-2)).clamp_min(1e-8)
    row=(rr.amax(-1)/norm-.25)/.75
    col=(cc.amax(-1)/norm-.125)/.875
    hot=z0.amax((-1,-2))/norm
    diag=[float((row-hot).mean()),float((col-hot).mean()),0.]
    ctx=max(range(3),key=lambda j:diag[j]+(.12 if j==2 else 0.))
    p=proposal(a,m,h)
    f=p.gather(2,t[:,None,:].expand(-1,p.shape[1],-1))
    recon=a[:,None]@F.one_hot(p,8).float()
    err=(recon-m[:,None]).abs();sq=err.square()
    rr=sq.sum(-1);cc=sq.sum(-2);e=sq.sum((-1,-2))
    def gain(axis):
        scale=((recon*m[:,None]).sum(axis,keepdim=True)+.42)/(recon.square().sum(axis,keepdim=True)+.42)
        s=scale.clamp(.15,3)
        return ((recon*s-m[:,None]).square()+.06*(s-1).square()).sum((-1,-2))
    log=F.log_softmax(head(c.encode(input_for(m,h)),q,'route'),dim=-1)
    log=log[:,None].expand(-1,p.shape[1],-1,-1).gather(-1,f[:,:,:,None]).squeeze(-1)
    scores=[e,err.sum((-1,-2)),e-.93*rr.amax(-1),e-.93*cc.amax(-1),gain(-1),gain(-2),e-.30*log.sum(-1)]
    return [acc(stock.gather(1,t),y)]+[acc(f[torch.arange(len(y)),s.argmin(-1)],y) for s in scores],int(p.shape[1]),ctx,diag
def choose(row,p):
    return max([0,*(j+1 for j in p)],key=lambda j:row['val'][j][0])
def prior_rows(rr):
    return [[r['val'][j+1][0]-r['val'][0][0] for j in range(S)] for r in rr]
def fixed(rr):
    return max(PAIRS,key=lambda p:sum(r['audit'][choose(r,p)][0] for r in rr))
def control(dev,eva):
    global_prior=[sum(col)/len(dev) for col in zip(*prior_rows(dev))]
    def by(c):return [r for r in dev if r['context']==c]
    prior={c:[(sum(x[j] for x in prior_rows(by(c)))+4*global_prior[j])/(len(by(c))+4) for j in range(S)] for c in range(3)}
    frozen={c:fixed(by(c) or dev) for c in range(3)}
    init=lambda vals:([4*x for x in vals],[4]*S)
    mem={c:init(v) for c,v in prior.items()};gm=init(global_prior)
    rows=[]
    for r in eva:
        c=r['context']
        out=dict(kind=r['kind'],context=c,stock=r['audit'][0],
                 hindsight=max(r['audit'][choose(r,p)][0] for p in PAIRS), arms={})
        for mode in MODES:
            if mode=='context_frozen':p=frozen[c]
            else:
                s,n={'context_carry':mem[c],'context_wipe':init(prior[c]),'global_carry':gm}[mode]
                p=sorted(range(S),key=lambda j:(-(s[j]/n[j]+.06/math.sqrt(n[j])),j))[:2]
            b=choose(r,p);reward=[r['val'][j+1][0]-r['val'][0][0] for j in p]
            if mode in ('context_carry','global_carry'):
                for j,x in zip(p,reward):s[j]+=x;n[j]+=1
            out['arms'][mode]=dict(acc=r['audit'][b],pair=p,chosen=b,feedback=reward,
                failed=sum(x<=0 for x in reward),candidate_scores=r['p']*(64+80*bool(b)),
                cmm_sequences=32*(6 in p)+80*(b==7),common_diagnostic_examples=32)
        rows.append(out)
    return rows
def main(ar):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=ar.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(ar.upstream/'cmm',ar.upstream/'plastic')))
    torch.manual_seed(ar.seed); c,head=C(),Reader();c.encode(torch.zeros(1,3,17))
    params=list(c.parameters())+list(head.parameters())
    opt=torch.optim.AdamW(params,lr=.003)
    for i in range(100):
        a,m,h,q,t,y=fixture(ar.seed,i,0,32,0,i%3)
        opt.zero_grad();p=head(c.encode(input_for(m,h)),q,'route')
        loss=F.cross_entropy(p.reshape(-1,8),y.flatten())
        assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
    c.eval();head.eval(); tables=[]
    with torch.no_grad():
        for split,num in enumerate((24,) if ar.pilot else (24,36)):
            n=6 if split else 3
            g=torch.Generator().manual_seed(9057+ar.seed*107+split*97063)
            order=torch.cat([torch.randperm(n,generator=g) for _ in range(num//n)]).tolist()
            rows=[]
            for i,k in enumerate(order):
                v,p,ctx,d=outputs(c,head,fixture(ar.seed,i,split,32,1,k))
                y,q,_,_=outputs(c,head,fixture(ar.seed,i,split,80,2,k))
                assert p==q
                rows.append(dict(val=v,audit=y,kind=k,p=p,context=ctx,diagnostic=d))
            tables.append(rows)
    dev=tables[0]
    rows=([x for start in range(0,24,6) for x in control(dev[:start]+dev[start+6:],dev[start:start+6])] if ar.pilot else control(*tables))
    with ar.out.open('x') as f:json.dump(dict(seed=ar.seed,params=sum(p.numel() for p in params),pilot=ar.pilot,operators=NAMES,trace=rows,tables=tables),f,separators=(',',':'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',required=True,type=int);p.add_argument('--upstream',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--pilot',action='store_true');main(p.parse_args())
