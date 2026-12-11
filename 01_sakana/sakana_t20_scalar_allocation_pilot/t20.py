import argparse,json,math,subprocess
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from t19 import diagnostics,build,Reader,CODE,input_for,packed,coeff,draw,decode,blob_sha,load_upstream,make_hybrid,acc
MODES=('concentrate','split','spread','frozen','carry','wipe')
def fixture(seed,i,split,n,lane):
    d=torch.Generator().manual_seed(180331+seed*1299407+split*3692591+i*78157+lane*28081)
    d0=torch.Generator().manual_seed(17333+seed*101693+split*784931+i*18353)
    g=lambda *s:torch.randn(s,generator=d)
    u=lambda *s:torch.rand(s,generator=d)
    h,v,q,t,y,_,_=draw(d,n,4+((i//3)%2),True)
    a=coeff(CODE,h,('global','delta')[(i//6)%2]);clean=a@v
    m=clean+.08*g(n,4,8); rows=torch.randperm(4,generator=d0)[:1+i%3].tolist()
    for j in rows:
        strength=.62+.42*float(torch.rand((),generator=d0))
        if split==0:m[:,j]+=strength*g(n,8)+.18*g(n,1)
        elif (i//3)%3==0:m[:,j]+=strength*(.78*g(n,8)*(u(n,8)<.62)+.64*g(n,1))
        elif (i//3)%3==1:m[:,j]+=strength*(.58*g(n,8)+.25*g(n,1));m[:,j]*=.58+.35*u(n,1)
        else:m[:,j]+=strength*g(n,8)*(u(n,1)<.65)
    return a,packed(m,.25),packed(clean+.11*g(n,4,8),.25),h,q,t,y,rows
def protocol_batches(seed,i,split,n,lane,order=None):
    a,m,extra,h,q,t,y,rows=fixture(seed,i,split,n,lane)
    if order is None:
        signal=diagnostics(a,m)[0];order=signal.argsort(descending=True).tolist()
        ratio=float(signal[order[1]]/(signal[order[0]]+1e-6))
    cols=torch.randperm(8,generator=torch.Generator().manual_seed(813113+seed*971+split*371+i*271))
    top,second,third=order[:3]
    first=(m[:,top,cols[:4]]-extra[:,top,cols[:4]]).abs().mean()
    base=m.clone();base[:,top,cols[:4]]=extra[:,top,cols[:4]]
    aa,bb,cc=base.clone(),base.clone(),base.clone()
    aa[:,top,cols[4:]]=extra[:,top,cols[4:]]
    bb[:,second,cols[4:]]=extra[:,second,cols[4:]]
    cc[:,second,cols[4:6]]=extra[:,second,cols[4:6]]
    cc[:,third,cols[6:]]=extra[:,third,cols[6:]]
    return a,[m,aa,bb,cc],h,q,t,y,rows,order,(ratio,float(first)) if lane==1 else None
def tables(seed,split,num,net):
    allr=[]
    with torch.no_grad():
      for i in range(num):
        ix=i+144 if split==2 else i
        a,m,h,q,t,y,rows,order,feat=protocol_batches(seed,ix,int(split==1),32,1)
        def score(a,m,h,t,y):
            ret=[]
            for b in m:
                p,k=decode(a,b,h,t);ret.append(acc(p,y))
            return ret,k
        v,k=score(a,m,h,t,y)
        a,m,h,q,t,y,rr,oo,_=protocol_batches(seed,ix,int(split==1),80,2,order)
        assert rr==rows and oo==order
        vv,kk=score(a,m,h,t,y);assert k==kk
        if net:
            cell,head=net
            ref=[acc(head(cell.encode(input_for(x,h)),q,'route').argmax(-1),y)[0] for x in m]
        else:ref=None
        allr.append(dict(raw_features=feat,damaged=rows,order=order,val=v,audit=vv,ref=ref,k=k))
    return allr
def control(dev,ev):
    med=torch.tensor([r['raw_features'] for r in dev]).median(0).values.tolist()
    def ctx(r):return sum((x>y)*(2**i) for i,(x,y) in enumerate(zip(r['raw_features'],med)))
    def rewards(rows):
        return [[r['val'][j+1][0]-r['val'][0][0] for r in rows] for j in range(3)]
    glob=[sum(x)/len(dev) for x in rewards(dev)]
    prior={c:[(sum(x)+4*glob[j])/(len(x)+4) for j,x in enumerate(rewards([d for d in dev if ctx(d)==c]))] for c in range(4)}
    frozen={c:max(range(3),key=prior[c].__getitem__) for c in prior}
    init=lambda c:([2*x for x in prior[c]],[2]*3)
    mem={c:init(c) for c in prior}
    out=[]
    for r in ev:
        c=ctx(r); z=dict(r);z.update(context=c,arms={},oracle=max(x[0] for x in r['audit'][1:]))
        for m in MODES:
            if m=='frozen':j=frozen[c]
            elif m in ('carry','wipe'):
                s,n=mem[c] if m=='carry' else init(c)
                j=max(range(3),key=lambda j:s[j]/n[j]+.08/math.sqrt(n[j]))
            else:j=MODES.index(m)
            rew=r['val'][j+1][0]-r['val'][0][0]
            if m=='carry':s[j]+=rew;n[j]+=1
            z['arms'][m]=dict(action=j,reward=rew,acc=r['audit'][j+1],values=112*8,candidates=112*r['k'],diagnostic_rows=128)
        out.append(z)
    return out
def main(p):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in json.loads(Path('UPSTREAM.json').read_text()).items():
        d=p.upstream/k
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==v['commit']
        assert all(blob_sha(d/f)==s for f,s in v['blobs'].items())
    net=None
    if not p.pilot:
        assert json.loads(Path('pilot_summary.json').read_text())['headroom']>=2
        C=build(make_hybrid(*load_upstream(p.upstream/'cmm',p.upstream/'plastic')))
        torch.manual_seed(p.seed);cell,head=C(),Reader();cell.encode(torch.zeros(1,3,17))
        params=list(cell.parameters())+list(head.parameters());opt=torch.optim.AdamW(params,lr=.003)
        for i in range(100):
            a,m,h,q,t,y,_,_,_=protocol_batches(p.seed,i,0,32,1)
            opt.zero_grad();z=head(cell.encode(input_for(m[i%4],h)),q,'route')
            loss=cross_entropy(z.reshape(-1,8),y.flatten());assert bool(torch.isfinite(loss))
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
        cell.eval();head.eval();net=(cell,head)
    d=tables(p.seed,0,24,None);e=tables(p.seed,2 if p.pilot else 1,24 if p.pilot else 48,net)
    with p.out.open('x') as f:json.dump(dict(pilot=p.pilot,seed=p.seed,dev=d,trace=control(d,e)),f,separators=(',',':'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pilot',action='store_true');main(p.parse_args())
