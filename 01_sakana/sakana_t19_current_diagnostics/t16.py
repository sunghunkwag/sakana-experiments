import argparse,itertools,json,math,subprocess,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from t8 import build,Reader
from t9 import CODE
from t11 import input_for
from t12 import packed
from t13 import coeff,draw
from t14 import proposal
from hybrid import blob_sha,load_upstream,make_hybrid
NAMES=('l2','l1','huber','trim_row','peak','cmm_mix')
S=len(NAMES)
def task(seed,i,split,n,lane):
    g=torch.Generator().manual_seed(900201+seed*999983+split*9510949+i*17029+lane*74131)
    k=4+(i%2);rail=('global','delta')[(i//2)%2];grid=(.25,.5)[(i//4)%2]
    h,v,q,t,y,_,_=draw(g,n,k,True);a=coeff(CODE,h,rail);m=a@v
    kind=(i//3)%3+3*split
    gauss=lambda shape:torch.randn(shape,generator=g)
    if kind==0:m+=.12*gauss(m.shape)
    if kind==1:m+=.60*gauss(m.shape)*(torch.rand(m.shape,generator=g)<.1)
    if kind==2:m+=.27*gauss((n,4,1))
    if kind==3:
        j=torch.randint(4,(n,),generator=g)
        m[torch.arange(n),j,:]+=.60*gauss((n,8))
    if kind==4:m+=.25*gauss((n,1,8))+.1*gauss(m.shape)
    if kind==5:m*=torch.exp(.4*gauss((n,4,1)))
    return a,packed(m,grid),h,q,t,y,kind
def acc(p,y):
    z=p==y;return [float(z.float().mean()),float(z.all(1).float().mean())]
def outputs(c,head,rec):
    a,m,h,q,t,y,_=rec
    clock={}
    start=time.perf_counter()
    stock=(a.transpose(1,2)@torch.linalg.solve(a@a.transpose(1,2)+.02*torch.eye(4),m)).argmax(-1).gather(1,t)
    p=proposal(a,m,h);final=p.gather(2,t[:,None,:].expand(-1,p.shape[1],-1))
    err=(a[:,None]@F.one_hot(p,8).float()-m[:,None]).abs()
    clock['common']=time.perf_counter()-start
    scores=[acc(stock,y)]
    for name in NAMES:
        start=time.perf_counter()
        if name=='l2':z=err.square().sum((-1,-2))
        if name=='l1':z=err.sum((-1,-2))
        if name=='huber':z=torch.where(err<.20,.5*err.square(),.20*(err-.10)).sum((-1,-2))
        if name=='trim_row':
            z=err.square().sum(-1);z=z.sum(-1)-.85*z.amax(-1)
        if name=='peak':z=err.amax((-1,-2))+.08*err.sum((-1,-2))
        if name=='cmm_mix':
            log=F.log_softmax(head(c.encode(input_for(m,h)),q,'route'),dim=-1)
            log=log[:,None].expand(-1,p.shape[1],-1,-1).gather(-1,final[:,:,:,None]).squeeze(-1)
            z=err.square().sum((-1,-2))-.30*log.sum(-1)
        pred=final[torch.arange(len(y)),z.argmin(-1)]
        scores.append(acc(pred,y));clock[name]=time.perf_counter()-start
    return scores,clock,p.shape[1],rec[-1]
def choose(val,pair):
    # Stable ties retain stock; untested controls have no effect.
    return max([0,*[x+1 for x in pair]],key=lambda j:val[j][0])
def control(dev,eva):
    pairs=list(itertools.combinations(range(S),2))
    frozen=max(pairs,key=lambda p:sum(r['test'][choose(r['val'],p)][0] for r in dev))
    prior=[sum(r['val'][j+1][0]-r['val'][0][0] for r in dev)/len(dev) for j in range(S)]
    mem={m:([4.0*x for x in prior],[4]*S) for m in ('carry','wipe')}
    out=[]
    for t in eva:
        vals,test=t['val'],t['test']
        line={'stock':test[0], 'kind':t['kind'],'actions':{}}
        for mode in ('carry','wipe','frozen'):
            if mode=='frozen': pair=list(frozen)
            else:
                s,n=mem[mode]
                if mode=='wipe':s,n=[4.0*x for x in prior],[4]*S
                pair=sorted(range(S),key=lambda j:(-(s[j]/n[j]+.06/math.sqrt(n[j])),j))[:2]
            best=choose(vals,pair)
            seen=[vals[j+1][0]-vals[0][0] for j in pair]
            if mode=='carry':
                for j,r in zip(pair,seen):s[j]+=r;n[j]+=1
            line[mode]=test[best]
            line['actions'][mode]=dict(pair=pair,selected=best,feedback=seen,failed=sum(x<=0 for x in seen),candidate_scores=t['p']*(64+(80 if best else 0)))
        out.append(line)
    return frozen,prior,out
def main(ar):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=ar.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(ar.upstream/'cmm',ar.upstream/'plastic')))
    torch.manual_seed(ar.seed);c,head=C(),Reader();c.encode(torch.zeros(1,3,17))
    ps=list(c.parameters())+list(head.parameters())
    op=torch.optim.AdamW(ps,lr=.003)
    for i in range(2 if ar.smoke else 100):
        a,m,h,q,t,y,kind=task(ar.seed,i,0,32,0)
        op.zero_grad();p=head(c.encode(input_for(m,h)),q,'route')
        loss=F.cross_entropy(p.reshape(-1,8),y.flatten())
        assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(ps,1.);op.step()
    c.eval();head.eval()
    tables=[];timing=[]
    with torch.no_grad():
      for split,num in enumerate((3,3) if ar.smoke else (18,36)):
        block=[]
        for i in range(num):
            val,s,p,k=outputs(c,head,task(ar.seed,i,split,32,1))
            y,t,q,kk=outputs(c,head,task(ar.seed,i,split,80,2))
            assert k==kk and p==q
            block.append(dict(val=val,test=y,kind=k,p=p));timing.append(dict(val=s,test=t))
        tables.append(block)
    fixed,prior,trace=control(*tables)
    with ar.out.open('x') as f:json.dump(dict(seed=ar.seed,models=[sum(p.numel() for p in ps)],operators=NAMES,frozen=fixed,prior=prior,tables=tables,trace=trace),f,separators=(',',':'))
    if ar.timing:
        with ar.timing.open('x') as f:json.dump(timing,f)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--timing',type=Path);p.add_argument('--smoke',action='store_true');main(p.parse_args())
