import argparse,json,numpy as np,itertools,pathlib
# hypothesis = cue sign, motor sign on left, motor sign on right; time dependence is withheld.
H=np.array(list(itertools.product([1,-1],repeat=3)))
S=[np.flatnonzero((H[:,1]==1)&(H[:,2]==1)),np.flatnonzero(H[:,1]==H[:,2]),np.arange(8)]
N=['frozen','cue_only','fixed_global','fixed_wide','grow','tabular_ctx','tabular_shared','oracle']
def init_q():
    z=np.zeros((7,2,2))
    for h in range(2):
        z[:,h,h]=.40
    return z
def task(r,j):
    p=j//8
    sg=-1 if r.random()<.82 else 1
    a=-1 if p>=1 and r.random()<.80 else 1
    b=-a if p>=2 else a
    timed=p==3
    return (sg,a,b,timed)
def belief(l,idx):
    y=l[idx]; z=np.exp(y-y.max())
    return z/z.sum()
def episode(env,state,name,r,train):
    # Common random slots; realized rollouts differ when actions differ.
    cue=1 if r[0,0]<.5 else -1
    x=0
    l,q=state
    goal=env[0]*cue
    trace=[]
    for t in range(10):
        a=1
        atrue=env[1+(x>=0)]*(-1 if env[3] and t%2 else 1)
        if name=='oracle':a=goal*atrue
        elif name.startswith('tabular'):
            zz=q[x+3,int(cue>0)]
            a=(-1 if r[t,1]<.5 else 1) if train and r[t,2]<.20 else (-1 if zz[0]>zz[1] else 1)
        elif name=='frozen': a=cue
        else:
            if name=='grow':
                i=0 if l.max()-l[S[0]].max()<3.0 else 1 if l.max()-l[S[1]].max()<3.0 else 2
            else:i={'cue_only':0,'fixed_global':1,'fixed_wide':2}[name]
            ids=S[i]; probs=belief(l,ids); hh=H[ids]
            a=1 if (probs@(hh[:,0]*cue*hh[:,1+(x>=0)]))>=0 else -1
            if train and r[t,2]<.06:a=-a
        dx=a*atrue*(-1 if r[t,3]<.12 else 1); nx=x+dx
        done=abs(nx)==4
        ok=done and nx==4*goal
        signal=bool(ok)^(r[t,4]<.10) if done else False
        if train:
            l+=np.where(a*H[:,1+(x>=0)]==dx,np.log(.88),np.log(.12))
            if done:
                l+=np.where((nx==4*H[:,0]*cue)==signal,np.log(.90),np.log(.10))
            if name.startswith('tabular'):
                i=(x+3,int(cue>0),int(a>0))
                trace.append(i)
                # Terminal observations supply reward; no truth labels.
                rew=(1. if signal else -.15) if done else -.02
                target=rew+(0. if done else .94*np.max(q[nx+3,int(cue>0)]))
                q[i]+=.38*(target-q[i])
                if done:
                    for j,k in enumerate(reversed(trace[:-1]),1):q[k]+=.14*(rew*.94**j-q[k])
        x=nx
        if done:return int(ok)
    return 0
def new():
    return np.where(np.all(H==1,axis=1),.9,0.).astype(float),init_q()
def run(seed):
    r=np.random.default_rng(seed); newenv=[task(r,j) for j in range(32)]; old=[(1,1,1,False),(-1,1,1,False),(1,-1,-1,False),(-1,-1,-1,False)]
    obs=r.random((36,8,10,5)); check=r.random((4,4,10,5))
    cases={}
    for name in N:
        states=[new() for _ in range(36)]; global_s=new()
        def get(i):return global_s if name=='tabular_shared' else states[i]
        for i,env in enumerate(old):
            for v in obs[i]:episode(env,get(i),name,v,True)
        before=np.mean([episode(env,get(i),name,v,False) for i,env in enumerate(old) for v in check[i]])
        ac=[]
        for j,e in enumerate(newenv):
            ac.append([episode(e,get(j+4),name,v,True) for v in obs[j+4]])
        after=np.mean([episode(env,get(i),name,v,False) for i,env in enumerate(old) for v in check[i]])
        cases[name]=dict(trials=ac,before=before,after=after)
    return cases
def summarize(x):
    m={}
    for k in N:
        a=np.array([i[k]['trials'] for i in x]); z=a[:,:,:4].mean(axis=(1,2))
        m[k]=dict(early=float(z.mean()),family=a[:,:,:4].reshape(len(x),4,8,4).mean(axis=(0,2,3)).tolist(),
            later=a[:,:,4:].mean(),drop=float(np.mean([i[k]['before']-i[k]['after'] for i in x])),
            old_before=float(np.mean([i[k]['before'] for i in x])),old_after=float(np.mean([i[k]['after'] for i in x])))
    top=max(N[1:4]+N[5:7],key=lambda k:m[k]['early'])
    def dif(k):
        y=np.array([np.asarray(i['grow']['trials'])[:k,:4].mean()-np.asarray(i['fixed_wide']['trials'])[:k,:4].mean() for i in x])
        rr=np.random.default_rng(9987).integers(len(x),size=(10000,len(x)))
        return np.percentile(y[rr].mean(1),[2.5,97.5]).tolist()
    ci=dif(32);ci2=dif(24)
    return dict(methods=m,fixed_best=top,grow_minus_best=m['grow']['early']-m[top]['early'],vs_wide_ci=ci,vs_wide_known_ci=ci2,
                promoted=bool(m['grow']['early']-m[top]['early']>=.05 and m['grow']['drop']<=.03 and min(ci[0],ci2[0])>0))
def main():
    p=argparse.ArgumentParser();p.add_argument('dir');a=p.parse_args()
    d=pathlib.Path(a.dir);d.mkdir(exist_ok=True)
    x=[run(i) for i in range(2020,2084)]
    for p,z in [('raw.json',x),('summary.json',summarize(x))]:
      (d/p).write_text(json.dumps(z,sort_keys=True,indent=2)+'\n')
    print(json.dumps(summarize(x)))
if __name__=='__main__':main()
