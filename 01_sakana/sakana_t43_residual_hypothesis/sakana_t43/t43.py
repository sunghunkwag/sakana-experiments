import argparse, json, pathlib, itertools
import numpy as np
D=8
I=np.eye(D)
ij=list(itertools.combinations(range(D),2))
K=len(ij)
B=np.zeros((K,D,D))
for k,(i,j) in enumerate(ij): B[k,i,j]=1; B[k,j,i]=-1
NAMES=['identity','ridge','procrustes','skew','coordinate','shuffle','historical_mean','carry','wipe','oracle']
FIXED=[0,1,2,3,4]
def cayley(w):
    A=np.einsum('k,kij->ij',w,B)
    return np.linalg.solve(I-A,I+A)
def skewfit(x,y,P):
    X=np.einsum('kij,nj->nik',B,y+x).reshape(-1,K)@P
    c=np.linalg.solve(X.T@X+.6*np.eye(P.shape[1]),X.T@(y-x).reshape(-1))
    return P@c
def planes(r):
    U=np.linalg.qr(r.normal(size=(D,D)))[0]
    return U.T
def rot(u,v,t):
    return I+(np.cos(t)-1)*(np.outer(u,u)+np.outer(v,v))+np.sin(t)*(np.outer(u,v)-np.outer(v,u))
def loss(Q,x,y):return float(np.sum((x@Q.T-y)**2)/max(np.sum(y*y),1e-12))
def basis(M,r):
    return np.linalg.eigh(M)[1][:,-r:]
def fixture():
    w=np.zeros(K);w[2]=.17;w[6]=-.08
    Q=cayley(w);A=np.einsum('k,kij->ij',w,B)
    assert np.allclose((Q-I),A@(Q+I))
    assert np.allclose(Q@Q.T,I)
def experiment(seed,dev):
    rng=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    r,m,s,t,sh=rng; U=planes(r)
    hist=np.zeros((K,K)); prior=np.zeros(K)
    rows=[]
    for j in range(24):
        phase=j//6
        a=(.30+.60*r.random())*r.choice([-1,1])
        assert abs(a)<1
        b=(.15+.67*r.random())*r.choice([-1,1])
        R=rot(U[0],U[1],a)
        if phase==1:
            R=R if j%2 else rot(U[1],U[2],a)
        if phase==2:
            R=rot(U[3],U[4],-a if j%3 else a)
        if phase==3:
            R=rot(U[4],U[5],b)@rot(U[2],U[4],a) if j%2 else rot(U[2],U[4],a)@rot(U[4],U[5],b)
        x=m.normal(size=(6,D)); y=x@R.T
        v=s.normal(size=(6,D)); vy=v@R.T
        u=t.normal(size=(32,D)); uy=u@R.T
        scale=[.22,.28,.33,.48 if not dev else .40][phase]
        y+=m.normal(0,scale,y.shape)
        vy+=s.normal(0,scale,vy.shape)
        if phase>=2:
            y+=m.standard_t(5,size=y.shape)*(0.11 if dev else .17)
            vy+=s.standard_t(5,size=vy.shape)*(0.11 if dev else .17)
        W=np.linalg.solve(x.T@x+.9*I,x.T@(y-x)).T+I
        A,_,C=np.linalg.svd(y.T@x+1.3*I); pro=A@C
        if np.linalg.det(pro)<0:
            A[:,-1]*=-1;pro=A@C
        coeff=skewfit(x,y,np.eye(K))
        fixed=np.eye(K)[:,np.argsort(abs(coeff))[-4:]]
        coord=cayley(skewfit(x,y,fixed))
        old=cayley(prior)
        bad=cayley(skewfit(x,y[sh.permutation(len(y))],np.eye(K)))
        partial=np.stack([skewfit(np.delete(x,i,0),np.delete(y,i,0),np.eye(K)) for i in range(len(x))])
        fresh=partial.T@partial/len(partial)
        chosen=[]
        for cov in (.50*hist+.50*fresh,fresh):
            w2,w4=[skewfit(x,y,basis(cov,k)) for k in (2,4)]
            R2,R4=cayley(w2),cayley(w4)
            common=[cayley(coeff),R2,R4,cayley(.5*(w2+w4)),R2@R4,R4@R2]
            vl=[loss(z,v,vy) for z in common]
            idx=int(np.argmin(vl));chosen.append((idx,common[idx],vl))
        arms=[I,W,pro,cayley(coeff),coord,bad,old,chosen[0][1],chosen[1][1],R]
        rows.append(dict(j=j,phase=phase,choices=[z[0] for z in chosen],
                         matrices_differ=bool(np.linalg.norm(chosen[0][1]-chosen[1][1])>1e-9),
                         losses=[loss(z,u,uy) for z in arms],support_scores=[z[2] for z in chosen],
                         matrix_errors=[float(np.linalg.norm(z-R)**2/D) for z in arms]))
        hist=.76*hist+.24*fresh
        prior=.76*prior+.24*coeff
    return dict(seed=seed,rows=rows)
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def rows(data):return [r for x in data for r in x['rows']]
def arr(rs):return np.array([r['losses'] for r in rs])
def rel(a,b):return 100*(1-a/b)
def means(a):return dict(zip(NAMES,np.mean(a,axis=0)))
def audit(data,best):
    x=rows(data); ix=NAMES.index(best)
    early=arr([r for r in x if r['phase']==0]);late=arr([r for r in x if r['phase']>=2]);end=arr([r for r in x if r['phase']==3])
    ps=[]
    for s in data:
        a=arr(s['rows']).reshape(4,6,len(NAMES))
        es,ls,fs=a[0].mean(0),a[2:].mean((0,1)),a[3].mean(0)
        ps.append([rel(es[7],es[8]),rel(ls[7],ls[8]),rel(ls[7],ls[ix]),rel(fs[7],fs[8])])
    sd=np.array(ps); ci=np.percentile(sd[np.random.default_rng(43).integers(6,size=(20000,6)),1].mean(1),[2.5,97.5])
    d=late.mean(0); growth=float((sd[:,3]-sd[:,0]).mean()); joint=int(np.sum((sd[:,1]>0)&(sd[:,2]>0)))
    return dict(early=means(early),late=means(late),end=means(end),phases=[means(arr([r for r in x if r['phase']==i])) for i in range(4)],best=best,ci=ci.tolist(),per_seed=ps,joint=joint,growth_pp=growth,
                relative_late_wipe=rel(d[7],d[8]),relative_late_fixed=rel(d[7],d[ix]),
                narrow=bool(rel(d[3],d[0])>=20 and rel(d[3],d[1])>=5 and d[3]<d[5]),
                rsi=bool(rel(d[7],d[8])>=5 and rel(d[7],d[ix])>=5 and ci[0]>0 and joint>=5 and growth>=2),
                choices_different=sum(r['choices'][0]!=r['choices'][1] for r in x),matrices_different=sum(r['matrices_differ'] for r in x))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev','audit','replay']);p.add_argument('--dir',default='raw')
    a=p.parse_args();d=pathlib.Path(a.dir);d.mkdir(exist_ok=True);fixture()
    dev=a.mode=='dev'; seeds=range(1117,1120) if dev else range(1121,1127) if a.mode=='audit' else [1121]
    if not dev:
        cfg=json.loads(pathlib.Path('raw/dev.json').read_text());assert cfg['gate_open']
    data=[experiment(s,dev) for s in seeds]
    for z in data:dump(d/f"{z['seed']}.json",z)
    if dev:
        x=arr(rows(data));m=x.mean(0);i=min(FIXED,key=lambda j:m[j])
        h=rel(x[:,FIXED+[6,7,8]].min(1).mean(),m[i])
        ans=dict(means=means(x),best=NAMES[i],headroom=h,gate_open=bool(h>=5))
        dump(d/'dev.json',ans);print(ans)
    if a.mode=='audit':
        out=audit(data,cfg['best']);dump(d/'audit.json',out);print(json.dumps(out))
if __name__=='__main__':main()
