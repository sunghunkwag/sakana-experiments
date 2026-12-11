import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from theta import WeightSpacePipeline
from theta.configuration import ThetaConfig
import pilot

K=8
class Decoder:
 def __init__(self,w,pca,ck):
    self.w=w
    torch.manual_seed(811)
    self.p=WeightSpacePipeline.from_pretrained(str(ck),local_files_only=True,config=ThetaConfig(**json.loads((ck/'model/config.json').read_text()))).to('cpu')
    self.p.model.eval().requires_grad_(False)
    win=self.p.prepare_state({pilot.KEY:w})[0]
    assert int(win.mask.any(-1).sum())==3
    self.pos=win.pos[:3]
    self.sig={k:v[:3] for k,v in win.signals.items()}
    states=[w]+[w+.32*v.reshape_as(w) for v in pca]+[w-.32*v.reshape_as(w) for v in pca]
    with torch.no_grad():
        toks=[self.p.tokenizer.tokenize({pilot.KEY:s})[0] for s in states]
        z=torch.stack(self.p.model.encode(toks,[self.pos]*len(toks),signals=[self.sig]*len(toks),batch_size=6)).clone()
    self.z0=z[0]
    self.dir=(z[1:1+K]-z[1+K:])*.5
    self.last=self.p.model.autoencoder.decoder.output_layer
 def dec(self,z):
    self.calls+=1
    n=len(z)
    return self.p.model.decode(z,self.pos,signals={k:v.unsqueeze(0).expand(n,*v.shape) for k,v in self.sig.items()},batch_size=24)
 @torch.no_grad()
 def chart(self):
    self.calls=0
    z=self.z0; D=self.dir
    self.y0=self.dec(z[None])[0]
    # These are the previous experiment's secants at their original scale.
    zz=self.dec(torch.cat([z+D,z-D]))
    old=(zz[:K]-zz[K:]).reshape(K,-1)/.64
    sec=torch.linalg.svd(old,full_matrices=False).Vh
    eps=.08
    yy=self.dec(torch.cat([z+eps*D,z-eps*D]))
    J=(yy[:K]-yy[K:]).reshape(K,-1)/(2*eps)
    u,s,v=torch.linalg.svd(J,full_matrices=False)
    assert s.min()>1e-7
    self.chart_basis=((u.T @ D.flatten(1))/s[:,None]).reshape_as(D)
    return v,sec,s.tolist()
 def head(self,c):
    return self.w[None] + (self.dec(self.z0[None]+torch.einsum('bk,kij->bij',c,self.chart_basis))-self.y0[None])

def headrun(h,y,w,variant,dec=None,b=None):
    start=time.perf_counter()
    err=[]; dev=[]; grad_checks=[]
    B,T,_=h.shape
    c=h.new_zeros(B,K)
    wt=w[None].expand(B,-1,-1).clone()
    for t in range(T):
        c=c.detach().requires_grad_(variant=='exact')
        if variant=='exact':
            wt=dec.head(c)
            if t==0: assert torch.allclose(wt,w[None],atol=2e-6)
        elif variant=='linear':
            wt=w[None]+(c@b).reshape(B,3,256)
        x=h[:,t]; target=y[:,t]
        with torch.no_grad():
            r=target-torch.einsum('bij,bj->bi',wt,x)
            err.append(r.square().mean(-1).tolist())
            grad=r[:,:,None]*x[:,None,:]/(1e-4+x.square().sum(-1)[:,None,None])
            if t:
                j=(t*13)%min(t,24)
                hx=h[:,j]; yr=y[:,j]-torch.einsum('bij,bj->bi',wt,hx)
                grad=.75*grad+.25*yr[:,:,None]*hx[:,None,:]/(1e-4+hx.square().sum(-1)[:,None,None])
            grad=grad-.004*(wt-w)
            if variant=='exact':
                d0=w[None]+(c.detach()@b).reshape_as(wt)
                dd=(wt-d0).flatten(1).norm(dim=1)
                dd_rel=dd/((wt-w).flatten(1).norm(dim=1)+1e-6)
                dev.append([dd.mean().item(),dd_rel.mean().item()])
        if variant=='exact':
            dc,=torch.autograd.grad(wt,c,grad_outputs=grad)
            assert torch.isfinite(dc).all() and torch.isfinite(wt).all()
            if t in (0,5,24,48,71):
                gg=(grad.flatten(1)@b.T)
                cs=torch.nn.functional.cosine_similarity(dc,gg).mean()
                grad_checks.append([t,cs.item(),dc.norm().item(),(dc-gg).norm().item()])
            c=(c+.60*dc).detach()
        elif variant=='linear':
            c=c+.60*(grad.flatten(1)@b.T)
        elif variant=='dense':
            wt=wt+.60*grad
        elif variant=='frozen':
            pass
    arr=np.asarray(err).T/(y.square().mean(dim=(1,2)).numpy()[:,None]+1e-9)
    vals={nm:arr[:,x:j].mean(1).tolist() for nm,x,j in [('old',0,24),('new_early',24,36),('new_late',36,48),('return_early',48,60),('return_late',60,72)] if j<=T}
    plus=dict(seconds=time.perf_counter()-start,mean_exact_minus_tangent= np.mean(dev[1:],axis=0).tolist() if len(dev)>1 else None,gradient_checks=grad_checks)
    return vals,plus

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',default='../model200');ap.add_argument('--delta',default='result/theta_decoder_delta.pt')
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--out',default='nonlinear_result')
    a=ap.parse_args()
    torch.set_num_threads(3)
    hd=pilot.train(71,False,180 if not a.smoke else 2)
    w,v,*_=pilot.source(hd)
    ck=Decoder(w,v,Path(a.checkpoint))
    H=[];Y=[]
    ids=[5303] if a.smoke else list(range(5311,5323))
    for s in ids:
        x,y,d=pilot.make(s,1,(0,2+s%2,0),24)
        with torch.no_grad(): h,_=hd(x,d)
        H.append(h[0]);Y.append(y[0,2:])
    h=torch.stack(H); y=torch.stack(Y)
    if a.smoke:
        h=h[:,:6];y=y[:,:6]
    arms={}; diag={}
    for key,kind,b in [('dense','dense',None),('pca','linear',v),('frozen','frozen',None)]:
        arms[key],diag[key]=headrun(h,y,w,kind,b=b)
    for name in ('raw','tuned'):
        if name=='tuned':
            p=torch.load(a.delta,weights_only=True)['output_weight_delta']
            with torch.no_grad():ck.last.weight.add_(p.to(ck.last.weight))
        basis,sec,S=ck.chart()
        for key,kind,b in [('exact','exact',basis),('tangent','linear',basis),('secant','linear',sec)]:
            label=name+'_'+key
            arms[label],diag[label]=headrun(h,y,w,kind,dec=ck,b=b)
            diag[label].update(singular_values=S,online_decoder_calls=h.shape[1] if key=='exact' else 0,setup_decoder_calls=3)
            print(label,diag[label],flush=True)
    means={k:{f:float(np.mean(z)) for f,z in d.items()} for k,d in arms.items()}
    cf={}
    gate=False
    if not a.smoke:
        for ctrl in ('tuned_tangent','tuned_secant','raw_exact','dense','pca'):
            d=np.array(arms[ctrl]['new_early'])-np.array(arms['tuned_exact']['new_early'])
            ci=np.quantile(np.random.default_rng(9001).choice(d,(10000,len(d))).mean(1),[.025,.975]).tolist()
            cf[ctrl]=dict(wins=int((d>0).sum()),relative=1-means['tuned_exact']['new_early']/means[ctrl]['new_early'],diff_ci=ci)
        gate=all(cf[c]['wins']>=9 and cf[c]['relative']>=.05 for c in ['dense','tuned_tangent']) and means['tuned_exact']['return_early']<=1.02*means['dense']['return_early']
    out=Path(a.out);out.mkdir(exist_ok=True)
    z=dict(seeds=ids,means=means,contrasts=cf,diag=diag,gate_pass=gate)
    for name,value in [('summary',z),('raw',arms)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps(z),flush=True)
if __name__=='__main__':main()
