import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import pilot
from nonlinear import Decoder,headrun

def vecnorm(x):
    return x.flatten(1).norm(dim=1).reshape(-1,1,1)

def run(dec,h,y,w,basis=None):
    began=time.perf_counter(); dec.calls=0
    T=h.shape[1]; n=len(h)
    dec0=dec.dec(dec.z0[None]).detach()[0]
    z=dec.z0[None].expand(n,-1,-1).clone()
    err=[]; norms=[]; step_dists=[]; active=[]; outside=[]; targets=[]; clips=[]
    for t in range(T):
        z=z.detach().requires_grad_(True)
        wt=w[None]+(dec.dec(z)-dec0[None])
        with torch.no_grad():
            if t==0: assert torch.allclose(wt,w[None],atol=2e-6)
            x=h[:,t]; target=y[:,t]
            r=target-torch.einsum('bij,bj->bi',wt,x)
            err.append(r.square().mean(-1).tolist())
            if t: norms.extend((vecnorm(wt-prev)/last_target.clamp_min(1e-9)).flatten().tolist())
            grad=r[:,:,None]*x[:,None,:]/(1e-4+x.square().sum(-1)[:,None,None])
            if t:
                j=(t*13)%min(t,24)
                hx=h[:,j]; ro=y[:,j]-torch.einsum('bij,bj->bi',wt,hx)
                grad=.75*grad+.25*ro[:,:,None]*hx[:,None,:]/(1e-4+hx.square().sum(-1)[:,None,None])
            grad=grad-.004*(wt-w)
        dz,=torch.autograd.grad(wt,z,grad_outputs=grad)
        with torch.no_grad():
            if basis is not None:
                dc=dz.flatten(1)@basis.flatten(1).T
                dz=(dc@basis.flatten(1)).reshape_as(dz)
            d=dz/vecnorm(dz).clamp_min(1e-10)
            # Measuring a scalar gain does not create or impose a low-rank chart.
            eps=.015
            wp=w[None]+(dec.dec(z+eps*d)-dec0[None])
            gain=vecnorm(wp-wt)/eps
            req=.60*vecnorm(grad)
            raw=req/gain.clamp_min(1e-7)
            alpha=raw.clamp_max(.75)
            prev=wt.detach();last_target=req
            step=alpha*d
            assert torch.isfinite(step).all() and torch.isfinite(wt).all()
            z=z.detach()+step
            clips.extend((raw>.75).flatten().tolist())
            step_dists.extend(vecnorm(step).flatten().tolist())
            targets.extend(req.flatten().tolist())
            active.extend((step.flatten(1).abs()>1e-7).sum(1).tolist())
    q=z-dec.z0
    assert np.isfinite(norms).all()
    den=y.square().mean(dim=(1,2)).numpy()[:,None]+1e-9
    arr=np.asarray(err).T/den
    spans=[('old',0,24),('new_early',24,36),('new_late',36,48),('return_early',48,60),('return_late',60,72)]
    vals={nm:arr[:,i:j].mean(1).tolist() for nm,i,j in spans if j<=T}
    diag=dict(seconds=time.perf_counter()-began,decoded_calls_total=dec.calls,online_backward_calls=T,
       coordinates=int(dec.z0.numel()),shape=list(dec.z0.shape),minimum_coordinates_moved=int(min(active)),
       median_coordinates_moved=float(np.median(active)),max_coordinates_moved=int(max(active)),
       cap_rate=float(np.mean(clips)),realized_over_target_norm_percentiles=np.quantile(norms,[.05,.5,.95]).tolist(),
       mean_final_z_distance=vecnorm(q).mean().item(),mean_latent_step=float(np.mean(step_dists)))
    if basis is None:
        # Diagnostic only: fraction of realized displacement outside former chart.
        Q=torch.linalg.qr(dec.chart_basis.flatten(1).T).Q
        u=q.flatten(1); oy=u-u@Q@Q.T
        diag['outside_eight_chart_fraction']=(oy.norm(dim=1)/u.norm(dim=1)).mean().item()
    return vals,diag

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',default='../model200')
    ap.add_argument('--delta',default='result/theta_decoder_delta.pt')
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--out',default='full_result')
    a=ap.parse_args()
    torch.set_num_threads(3)
    hd=pilot.train(71,False,2 if a.smoke else 180)
    w,p,*_=pilot.source(hd)
    dec=Decoder(w,p,Path(a.checkpoint))
    seeds=[5403] if a.smoke else list(range(5411,5423))
    H=[];Y=[]
    for s in seeds:
        x,y,d=pilot.make(s,1,(0,2+s%2,0),24)
        with torch.no_grad(): feat,_=hd(x,d)
        H.append(feat[0]);Y.append(y[0,2:])
    h,y=map(torch.stack,(H,Y))
    if a.smoke:h,y=h[:,:6],y[:,:6]
    arms={};diag={}; t0=time.perf_counter()
    for kind in ('dense','frozen'):
        arms[kind],diag[kind]=headrun(h,y,w,kind)
    for key in ('raw','tuned'):
        if key=='tuned':
            D=torch.load(a.delta,weights_only=True)['output_weight_delta']
            with torch.no_grad(): dec.last.weight.add_(D.to(dec.last.weight))
        dec.chart()
        arms[key+'_full'],diag[key+'_full']=run(dec,h,y,w)
        print(key+'_full',diag[key+'_full'],flush=True)
        if key=='tuned':
            arms['tuned_eight'],diag['tuned_eight']=run(dec,h,y,w,basis=dec.chart_basis)
            print('tuned_eight',diag['tuned_eight'],flush=True)
    means={k:{f:float(np.mean(v)) for f,v in d.items()} for k,d in arms.items()}
    cf={};gate=False
    if not a.smoke:
       for ctrl in ['dense','tuned_eight','raw_full']:
           d=np.array(arms[ctrl]['new_early'])-np.array(arms['tuned_full']['new_early'])
           cf[ctrl]=dict(wins=int((d>0).sum()),relative=1-means['tuned_full']['new_early']/means[ctrl]['new_early'],
              paired_ci=np.quantile(np.random.default_rng(9101).choice(d,(10000,len(d))).mean(1),[.025,.975]).tolist())
       gate=all(cf[c]['wins']>=9 and cf[c]['relative']>=.05 for c in ['dense','tuned_eight']) and means['tuned_full']['return_early']<=1.02*means['dense']['return_early']
    out=Path(a.out);out.mkdir(exist_ok=True)
    s=dict(seeds=seeds,means=means,contrasts=cf,diag=diag,gate=gate,step_loops_wall_seconds=time.perf_counter()-t0)
    for name,body in [('summary',s),('raw',arms)]:
       (out/(name+'.json')).write_text(json.dumps(body,indent=2,allow_nan=False)+'\n')
    print(json.dumps(s),flush=True)
if __name__=='__main__':main()
