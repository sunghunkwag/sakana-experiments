import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from app.vjepa_2_1.models.predictor import VisionTransformerPredictor
from ncps.torch.cfc_cell import CfCCell
from theta import WeightSpacePipeline
from theta.configuration import ThetaConfig

KEY='classifier.out_proj.weight'
K=8
def make(seed, B, regimes, length):
    r=np.random.default_rng(seed)
    A=np.array([[0.,-1.,.25],[1.,0.,-.55],[-.25,.55,0.]])
    R=np.array([[0.,.25,-1.],[-.25,0.,.5],[1.,-.5,0.]])
    dt=r.choice([.20,.45,.85,1.30],(B,len(regimes)*length+2))
    out=np.zeros((*dt.shape,3),np.float32)
    x=r.normal(size=(B,3))*.35
    speed=r.uniform(.78,1.22,(B,1))
    for i in range(dt.shape[1]):
        phase=min(max(i-2,0)//length,len(regimes)-1)
        mode=regimes[phase]
        a={0:A,1:.72*A+.45*R,2:-.75*A+.8*R,3:-.35*A-R}[mode]
        d=dt[:,i,None]
        drift=speed*(np.tanh(x)@a.T)-.39*x
        x=x+.55*d*drift + r.normal(size=x.shape)*.29*np.sqrt(d)
        out[:,i]=x
    views=np.stack([out,np.sin(out),out[:, :, [1,2,0]], np.roll(out,1,axis=2)],axis=2)
    feature=np.concatenate([views,views**2,np.tanh(2*views),np.broadcast_to(dt[:,:,None,None],(*views.shape[:-1],3))],-1)
    feature+=r.normal(size=feature.shape)*.075
    return tuple(torch.tensor(q,dtype=torch.float32) for q in (feature,out,dt))

class Hybrid(nn.Module):
 def __init__(self):
    super().__init__()
    self.jepa=VisionTransformerPredictor(img_size=2,patch_size=1,num_frames=3,tubelet_size=1,embed_dim=12,predictor_embed_dim=24,depth=4,num_heads=3,n_output_distillation=1,use_rope=True,use_mask_tokens=True,return_all_tokens=True,modality_embedding=False)
    self.cell=CfCCell(24,40,backbone_units=48)
    self.expand=nn.Linear(64,256)
    self.head=nn.Linear(256,3,bias=False)
 def forward(self,obs,dt,reset=False):
    b,t,_,dim=obs.shape
    x=torch.cat([obs[:,:-2],obs[:,1:-1]],dim=2).reshape(-1,8,dim)
    m=torch.arange(12).expand(len(x),-1)
    y, yctx=self.jepa(x,m[:,:8],m[:,8:])
    pred=y.reshape(b,t-2,4,dim)
    yp=torch.cat([pred.mean(2),obs[:,1:-1].mean(2)],-1)
    h=obs.new_zeros(b,40); hs=[]
    for i in range(t-2):
        _,h=self.cell(yp[:,i],torch.zeros_like(h) if reset else h,dt[:,i+1,None])
        hs.append(h)
    f=torch.tanh(self.expand(torch.cat([yp,torch.stack(hs,dim=1)],-1)))
    aux=F.mse_loss(pred,obs[:,2:])+0.25*F.mse_loss(yctx.reshape(-1,8,dim),x)
    return f,aux

def train(seed,reset,n):
    torch.manual_seed(seed)
    model=Hybrid()
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    for i in range(n):
        X,Y,D=make(19000+i,8,(i%2,),20)
        f,aux=model(X,D,reset)
        loss=F.mse_loss(model.head(f),Y[:,2:])+.25*aux
        opt.zero_grad();loss.backward();opt.step()
    return model.eval()

def source(model,n=32):
    x,y,d=make(38001,n,(0,1),24)
    with torch.no_grad():
      h,_=model(x,d)
      w=model.head.weight
      gs=[]
      for i in range(n):
        j=i%2
        for span in [slice(24*j,24*j+8),slice(24*j+8,24*j+16),slice(24*j+16,24*j+24)]:
          H=h[i,span];Y=y[i,2:][span]
          gs.append(((Y-H@w.T).T@H/len(H)).flatten())
    _,s,v=torch.linalg.svd(torch.stack(gs),full_matrices=False)
    assert s[K-1]>1e-6
    return w.detach().clone(), v[:K],h.detach(),y[:,2:].detach()

def make_theta(w,pca,checkpoint,H,Y,output):
    ck=Path(checkpoint)
    conf=ThetaConfig(**json.loads((ck/'model/config.json').read_text()))
    p=WeightSpacePipeline.from_pretrained(str(ck),local_files_only=True,config=conf).to('cpu')
    p.model.eval().requires_grad_(False)
    win=p.prepare_state({KEY:w})[0]
    active=int(win.mask.any(-1).sum());assert active==3
    pos=win.pos[:3];sig={k:v[:3] for k,v in win.signals.items()}
    scales=.32
    states=[w]+[w+scales*v.reshape_as(w) for v in pca]+[w-scales*v.reshape_as(w) for v in pca]
    with torch.no_grad():
        toks=[p.tokenizer.tokenize({KEY:z})[0] for z in states]
        z=torch.stack(p.model.encode(toks,[pos]*len(toks),signals=[sig]*len(toks),batch_size=6))
    zr=z[:1]; directions=(z[1:1+K]-z[1+K:])*.5
    latent=torch.cat([zr,zr+directions,zr-directions])
    s={k:v.unsqueeze(0).expand(len(latent),*v.shape) for k,v in sig.items()}
    last=p.model.autoencoder.decoder.output_layer
    capture=[]
    handler=last.register_forward_pre_hook(lambda _,ins:capture.append(ins[0].detach()))
    with torch.no_grad():
        raw=p.model.decode(latent,pos,signals=s,batch_size=6).clone()
    handler.remove()
    hid=torch.cat(capture)
    D=(hid[1:1+K]-hid[1+K:])/(2*scales)
    w_dec=last.weight.detach().clone().float()
    ref=(raw[1:1+K]-raw[1+K:])/(2*scales)
    assert torch.allclose(F.linear(D.float(),w_dec),ref.float(),atol=1e-4)
    U=torch.linalg.svd(D.flatten(0,1).float(),full_matrices=False).Vh[:K]
    P=nn.Parameter(torch.zeros(256,K))
    opt=torch.optim.Adam([P],lr=.005)
    R=D.float() @ U.T
    # Learn the real decoder's output weight increment on source support/query.
    for epoch in range(64):
        j=epoch%2
        sup=H[:,24*j:24*j+8]; sy=Y[:,24*j:24*j+8]
        q=H[:,24*j+8:24*j+20]; qy=Y[:,24*j+8:24*j+20]
        mat=(ref.float()+R@P.T).reshape(K,-1)
        B=torch.linalg.qr(mat.T).Q.T
        g=torch.einsum('bti,bth->bih',sy-sup@w.T,sup).reshape(len(sup),-1)/8
        g=(g@B.T@B).reshape(-1,3,256)
        nw=w[None]+ .25*g/(sup.square().sum(-1).mean(-1)[:,None,None]+1e-6)
        held=torch.einsum('bti,bji->btj',q,nw)
        obj=F.mse_loss(held,qy)+.002*P.square().mean()
        opt.zero_grad();obj.backward();opt.step()
    delta=P.detach()@U
    assert delta.norm()>0
    with torch.no_grad():
        last.weight.copy_((w_dec+delta).to(last.weight))
        tuned=p.model.decode(latent,pos,signals=s,batch_size=6).clone()
    expected=(ref.float()+R@P.detach().T)
    measured=(tuned[1:1+K]-tuned[1+K:])/(2*scales)
    assert torch.allclose(expected,measured.float(),atol=2e-4)
    torch.save({'output_weight_delta':delta,'subspace_rank':K,'tensor_name':'decoder.output_layer.weight'},output/'theta_decoder_delta.pt')
    def orth(a):
        _,q,v=torch.linalg.svd(a.reshape(K,-1),full_matrices=False)
        assert q[-1]>1e-7
        return v.numpy()
    return orth(ref),orth(measured),dict(delta_norm=delta.norm().item(),delta_relative=(delta.norm()/w_dec.norm()).item(),relative_raw_output_change=(torch.linalg.norm(tuned-raw)/torch.linalg.norm(raw)).item(), raw_anchor_relative=(torch.linalg.norm(raw[0]-w)/torch.linalg.norm(w)).item())

def evaluate(H,Y,W,B=None,replay=False,frozen=False):
    w=W.copy(); errs=[]; old=[]; initial=[]
    for t,(h,y) in enumerate(zip(H,Y)):
        pred=w@h; errs.append(float(np.mean((pred-y)**2)))
        initial.append(float(np.mean((W@h-y)**2)))
        if frozen:continue
        u=np.outer(y-pred,h)/(1e-4+h@h)
        if replay and old:
          hh,yy=old[(t*13)%len(old)]
          u=.75*u+.25*np.outer(yy-w@hh,hh)/(1e-4+hh@hh)
        u-=.004*(w-W)
        if B is not None:
          g=u.ravel();u=((g@B.T)@B).reshape(w.shape)
        w+=.60*u
        if t<24:old.append((h,y))
    d=np.mean(Y**2)+1e-9
    s=[slice(0,24),slice(24,36),slice(36,48),slice(48,60),slice(60,72)]
    return dict(zip(['old','new_early','new_late','return_early','return_late'],[float(np.mean(errs[z])/d) for z in s]))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',default='../model200')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(3)
    started=time.perf_counter()
    out=Path('smoke' if args.smoke else 'result');out.mkdir(exist_ok=True)
    full=train(71,False,2 if args.smoke else 180)
    reset=train(71,True,2 if args.smoke else 180)
    print('trained backbones',time.perf_counter()-started,flush=True)
    w,p,Hc,Yc=source(full)
    W=w.numpy()
    torch.manual_seed(811)
    base,tuned,diag=make_theta(w,p,args.checkpoint,Hc,Yc,out)
    print(diag,flush=True)
    rand=np.linalg.qr(np.random.default_rng(5197).normal(size=(768,K)))[0].T
    rows={}
    for seed in ([5199] if args.smoke else range(5201,5213)):
        regime=2+(seed%2)
        x,y,dt=make(seed,1,(0,regime,0),24)
        with torch.no_grad():
            h,aux=full(x,dt);hr,auxr=reset(x,dt,True)
        h=h[0].numpy();yr=y[0,2:].numpy()
        q={'jepa_aux':float(aux),'reset_jepa_aux':float(auxr)}
        for key,b in [('raw_theta',base),('tuned_theta',tuned),('pca',p.numpy()),('random',rand),('dense',None)]:
          for replay in [False,True]:
            q[key+('_replay' if replay else '')]=evaluate(h,yr,W,b,replay)
        q['frozen']=evaluate(h,yr,W,frozen=True)
        q['reset_cfc_dense_replay']=evaluate(hr[0].numpy(),yr,reset.head.weight.detach().numpy(),replay=True)
        rows[seed]=q
    names=[k for k in next(iter(rows.values())) if isinstance(next(iter(rows.values()))[k],dict)]
    scores={k:{m:float(np.mean([r[k][m] for r in rows.values()])) for m in next(iter(rows.values()))[k]} for k in names}
    winner=min(['pca_replay','random_replay','dense_replay','reset_cfc_dense_replay'],key=lambda k:scores[k]['new_early'])
    oldwinner=min(['pca_replay','random_replay','dense_replay','reset_cfc_dense_replay'],key=lambda k:scores[k]['return_early'])
    contrasts={}
    for ctrl in [winner,'raw_theta_replay','dense_replay']:
        av='tuned_theta_replay'; dif=np.array([r[ctrl]['new_early']-r[av]['new_early'] for r in rows.values()])
        boot=np.random.default_rng(5300).choice(dif,(10000,len(dif)),replace=True).mean(1)
        contrasts[ctrl]={'wins':int((dif>0).sum()),'mean':float(dif.mean()),'relative':1-scores[av]['new_early']/scores[ctrl]['new_early'],'paired_bootstrap_95':np.quantile(boot,[.025,.975]).tolist()}
    old_degradation=scores['tuned_theta_replay']['return_early']/scores[oldwinner]['return_early']-1
    gate=len(rows)==12 and all(contrasts[k]['wins']>=9 and contrasts[k]['relative']>=.05 for k in [winner,'raw_theta_replay']) and old_degradation<=.02
    details={'score':scores,'contrasts':contrasts,'winner':winner,'retention_winner':oldwinner,'old_degradation':old_degradation,'gate_pass':gate,'theta':diag,'seconds':time.perf_counter()-started,'torch':torch.__version__}
    for name,payload in [('raw',rows),('summary',details)]:
        (out/(name+'.json')).write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(details),flush=True)
if __name__=='__main__':main()
