import argparse,json,math,subprocess
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from t18 import build,Reader,CODE,input_for,packed,coeff,draw,decode,blob_sha,load_upstream,make_hybrid,acc
MODES=('legacy_carry','legacy_wipe','current','hybrid_carry','hybrid_wipe')
def fixture(seed,i,split,n,lane):
    meta=torch.Generator().manual_seed(442433+seed*198791+(i//2)*10079+split*114053)
    c=(i%2+int(torch.randint(2,(1,),generator=meta)))%2
    u=float(torch.rand((),generator=meta))
    if split==0:
        rail=c if u<.55 else (c+2)%4 if u<.78 else int(torch.randint(4,(),generator=meta))
    else:
        mp=torch.randperm(4,generator=torch.Generator().manual_seed(1256+seed*703))
        target=int(mp[c+2*(i>=24)])
        rail=target if u<.84 else int(torch.randint(4,(),generator=meta))
    d=torch.Generator().manual_seed(639023+seed*1726271+split*37541341+i*33487+lane*5171)
    g=lambda *a:torch.randn(a,generator=d)
    rr=lambda *a:torch.rand(a,generator=d)
    h,v,q,t,y,_,_=draw(d,n,4+((i//2)%2),True)
    a=coeff(CODE,h,('global','delta')[c]);clean=a@v
    m=clean+.1*g(n,4,8)
    if split==0:m[:,rail,:]+=.84*g(n,8)
    else:
        kind=(i//2)%3
        if kind==0:m[:,rail,:]+=.52*g(n,1)+.36*g(n,8)
        if kind==1:m[:,rail,:]*=rr(n,1)*.61;m[:,rail,:]+=.25*g(n,8)
        if kind==2:m[:,rail,:]+=.90*g(n,8)*(rr(n,8)<.49)
        other=(rail+1)%4
        m[:,other,:]+=.20*g(n,8)*(rr(n,1)<.32)
    raw=packed(m,.25); extra=packed(clean+.10*g(n,4,8),.25)
    reads=[raw]
    for j in range(4):
        x=raw.clone(); x[:,j]=extra[:,j];reads.append(x)
    return a,reads,h,q,t,y,c,rail
def diagnostics(a,x):
    ab=a.transpose(1,2)
    r=[];r2=[];r3=[]
    for j in range(4):
        keep=[z for z in range(4) if z!=j]
        b=a[:,keep];bt=b.transpose(1,2)
        w=a[:,j:j+1]@bt@torch.linalg.inv(b@bt+.14*torch.eye(3))
        pred=w@x[:,keep];e=(pred-x[:,j:j+1]).squeeze(1).abs()
        norm=(1+w.square().sum(-1)).squeeze(-1).sqrt()
        r.append((e.square().mean(-1).sqrt()/norm).mean())
        r2.append((e.mean(-1)/norm).mean())
        r3.append((e.amax(-1)/norm).mean())
    energy=(x.square().mean(-1).sqrt()/(a.square().sum(-1).sqrt()+.2)).mean(0)
    bias=x.mean(-1).abs().mean(0)
    ridge=ab@torch.linalg.solve(a@ab+.05*torch.eye(4),x)
    resid=(x-a@ridge).abs().mean((0,2))
    return torch.stack([torch.stack(r),torch.stack(r2),torch.stack(r3),energy,-energy,bias,resid])
def tables(seed,split,num,net):
    out=[]
    with torch.no_grad():
        for i in range(num):
            score=[];aud=[]
            for lane,n,ret in ((1,32,score),(2,80,aud)):
                a,m,h,q,t,y,c,r=fixture(seed,i,split,n,lane)
                if lane==1:z=diagnostics(a,m[0]).tolist()
                for x in m:
                    p,k=decode(a,x,h,t);ret.append(acc(p,y))
                if lane==2 and net:
                    cell,head=net
                    diagref=[acc(head(cell.encode(input_for(x,h)),q,'route').argmax(-1),y) for x in m]
                else:diagref=None
            out.append(dict(c=c,hidden=r,val=score,audit=aud,candidates=k,signals=z,official=diagref))
    return out
def run(dev,ev):
    norm={}
    for c in range(2):
        x=torch.tensor([d['signals'] for d in dev if d['c']==c])
        norm[c]=x.mean(0)
    def z(d):
        t=torch.tensor(d['signals'])-norm[d['c']]
        return t/(t.std(-1,keepdim=True,unbiased=False)+.03)
    method=max(range(7),key=lambda k:sum(d['val'][int(z(d)[k].argmax())+1][0] for d in dev))
    prior={}
    for c in range(2):
        xs=[d['val'] for d in dev if d['c']==c]
        prior[c]=[sum(x[j+1][0]-x[0][0] for x in xs)/len(xs) for j in range(4)]
    def init(c):return [2*x for x in prior[c]],[2]*4
    memories={m:{c:init(c) for c in prior} for m in ('legacy_carry','hybrid_carry')}
    trace=[]
    for d in ev:
        c=d['c']; zt=z(d)[method].tolist()
        line=dict(c=c,hidden=d['hidden'],stock=d['audit'][0],oracle=max(x[0] for x in d['audit'][1:]),arms={})
        for m in MODES:
            if m=='current':j=max(range(4),key=zt.__getitem__)
            else:
                s,n=memories[m][c] if m in memories else init(c)
                j=max(range(4),key=lambda j:s[j]/n[j]+.12/math.sqrt(n[j])+(.20*zt[j] if m.startswith('hybrid') else 0))
            r=d['val'][j+1][0]-d['val'][0][0]
            if m in memories:s[j]+=r;n[j]+=1
            line['arms'][m]=dict(rail=j,acc=d['audit'][j+1],reward=r,diag_rows=128,reads=112,candidate_scores=112*d['candidates'])
        if d['official']:line['official']=[d['official'][0][0],d['official'][line['arms']['current']['rail']+1][0]]
        trace.append(line)
    return dict(trace=trace,method=method,prior=prior)
def main(ar):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=ar.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    C=build(make_hybrid(*load_upstream(ar.upstream/'cmm',ar.upstream/'plastic')))
    torch.manual_seed(ar.seed);cell,head=C(),Reader();cell.encode(torch.zeros(1,3,17))
    params=list(cell.parameters())+list(head.parameters());opt=torch.optim.AdamW(params,lr=.003)
    for i in range(100):
        _,m,h,q,_,y,_,_=fixture(ar.seed,i,0,32,0)
        opt.zero_grad();p=head(cell.encode(input_for(m[i%5],h)),q,'route')
        loss=cross_entropy(p.reshape(-1,8),y.flatten());assert bool(torch.isfinite(loss))
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
    cell.eval();head.eval()
    d=tables(ar.seed,0,24,None);e=tables(ar.seed,1,48,(cell,head))
    result=run(d,e);result.update(seed=ar.seed,dev=d,audit=e)
    with ar.out.open('x') as f:json.dump(result,f,separators=(',',':'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);main(p.parse_args())
