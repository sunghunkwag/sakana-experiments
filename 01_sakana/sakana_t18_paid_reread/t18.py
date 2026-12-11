import argparse,json,math,subprocess
from pathlib import Path
import torch
from torch.nn.functional import one_hot,cross_entropy
from t16 import build,Reader,CODE,input_for,packed,coeff,draw,proposal,blob_sha,load_upstream,make_hybrid,acc
MODES=('carry','wipe','frozen','balanced')
def fixture(seed,i,split,n,lane):
    # Explicit, pair-balanced context; latent rail varies between tasks.
    meta=torch.Generator().manual_seed(5233+seed*198791+(i//2)*10079+split*114053)
    c=(i%2+int(torch.randint(2,(1,),generator=meta)))%2
    u=float(torch.rand((),generator=meta))
    if split==0:
        rail=(c if u<.5 else (c+2)%4 if u<.75 else int(torch.randint(4,(),generator=meta)))
    else:
        rail=((c+2)%4 if u<.76 else c if u<.86 else int(torch.randint(4,(),generator=meta)))
    d=torch.Generator().manual_seed(91811+seed*1726271+split*37541341+i*33487+lane*5171)
    g=lambda *a:torch.randn(a,generator=d)
    rr=lambda *a:torch.rand(a,generator=d)
    h,v,q,t,y,_,_=draw(d,n,4+((i//2)%2),True)
    a=coeff(CODE,h,('global','delta')[c]); clean=a@v
    m=clean+.10*g(n,4,8)
    if split==0:
        m[:,rail,:]+=.88*g(n,8)
    else:
        drop=rr(n,1)<.45
        d1=.95*g(n,8)*(rr(n,8)<.60)+.29*g(n,1)
        d2=.22*g(n,8)+.20*g(n,1)
        m[:,rail,:]=torch.where(drop,d2,m[:,rail,:]+d1)
        m[:,(rail+1)%4,:]+=.29*g(n,8)*(rr(n,1)<.36)
    raw=packed(m,.25)
    extra=packed(clean+.10*g(n,4,8),.25)
    reads=[raw]
    for j in range(4):
        x=raw.clone();x[:,j]=extra[:,j];reads.append(x)
    return a,reads,h,q,t,y,c,rail
def decode(a,x,h,t):
    p=proposal(a,x,h)
    loss=((a[:,None]@one_hot(p,8).float()-x[:,None]).square()).sum((-1,-2))
    pred=p[torch.arange(len(h)),loss.argmin(-1)].gather(1,t)
    return pred,int(p.shape[1])
def tables(seed,split,num,net):
    out=[]
    with torch.no_grad():
        for i in range(num):
            ix=i if split!=2 else i+200
            val=[];aud=[]
            for lane,n,ret in ((1,32,val),(2,80,aud)):
                a,m,h,q,t,y,c,r=fixture(seed,ix,split==1,n,lane)
                for x in m:
                    p,k=decode(a,x,h,t)
                    ret.append(acc(p,y))
                if lane==2: aux=(m,h,q,y)
            out.append(dict(c=c,hidden_rail=r,val=val,audit=aud,menu=k,aux=aux))
    return out
def run(dev,ev,net):
    p={}
    for c in range(2):
        xs=[r['val'] for r in dev if r['c']==c]
        p[c]=[sum(x[j+1][0]-x[0][0] for x in xs)/len(xs) for j in range(4)]
    init=lambda prior:([x*2 for x in prior],[2]*4)
    carry={c:init(p[c]) for c in range(2)}
    f={c:max(range(4),key=p[c].__getitem__) for c in range(2)}
    rnd=[0,0]
    trace=[]
    for r in ev:
        c=r['c'];line={k:r[k] for k in ('c','hidden_rail','val','audit','menu')}
        line.update(stock=r['audit'][0],oracle=max(a[0] for a in r['audit'][1:]),arms={})
        for mode in MODES:
            if mode=='frozen':j=f[c]
            elif mode=='balanced':j=rnd[c]%4;rnd[c]+=1
            else:
                s,n=carry[c] if mode=='carry' else init(p[c])
                j=max(range(4),key=lambda j:s[j]/n[j]+.12/math.sqrt(n[j]))
            reward=r['val'][j+1][0]-r['val'][0][0]
            if mode=='carry':s[j]+=reward;n[j]+=1
            line['arms'][mode]=dict(rail=j,reward=reward,accuracy=r['audit'][j+1],charged_reads=112,values=896,candidate_scores=112*r['menu'])
        if net:
            with torch.no_grad():
                cell,head=net;m,h,q,y=r['aux']
                line['official_ref']=[acc(head(cell.encode(input_for(m[j],h)),q,'route').argmax(-1),y) for j in (0,f[c]+1)]
        trace.append(line)
    return dict(prior=p,frozen=f,trace=trace)
def main(ar):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=ar.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==h for f,h in v['blobs'].items())
    net=None
    if not ar.pilot:
        assert json.loads(Path('pilot_summary.json').read_text())['headroom_pp']>=3
        C=build(make_hybrid(*load_upstream(ar.upstream/'cmm',ar.upstream/'plastic')))
        torch.manual_seed(ar.seed);cell,head=C(),Reader();cell.encode(torch.zeros(1,3,17))
        params=list(cell.parameters())+list(head.parameters());opt=torch.optim.AdamW(params,lr=.003)
        for i in range(100):
            a,m,h,q,t,y,_,_=fixture(ar.seed,i,0,32,0)
            opt.zero_grad();z=head(cell.encode(input_for(m[i%5],h)),q,'route')
            loss=cross_entropy(z.reshape(-1,8),y.flatten())
            assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
        cell.eval();head.eval();net=(cell,head)
    d=tables(ar.seed,0,24,None)
    e=tables(ar.seed,2 if ar.pilot else 1,24 if ar.pilot else 48,net)
    result=run(d,e,net); result.update(seed=ar.seed,pilot=ar.pilot)
    with ar.out.open('x') as f:json.dump(result,f,separators=(',',':'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pilot',action='store_true');main(p.parse_args())
