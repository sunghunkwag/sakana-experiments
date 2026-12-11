'use strict';
const SEEDS=Array.from({length:48},(_,i)=>8101+i), GENERATIONS=4, BUDGET=48;
const ARMS=['recursive','wipe','fixedMeta','uniform','local','block','schema'];
const FROZEN={uniform:[1,1,1],local:[1,0,0],block:[0,1,0],schema:[0,0,1]};
const SCHEMAS=[0x0000,0xffff,0xaaaa,0x5555,0x3333,0xcccc,0x0f0f,0xf0f0,0x00ff,0xff00];
function rng(s){let t=s|0; return n=>{t=(t+0x6d2b79f5)|0; let z=Math.imul(t^(t>>>15),t|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)%n;};}
function salt(s,...ks){let x=s|0;for(const k of ks)x=(Math.imul(x,1664525)+k+1013904223)|0;return x;}
function parity(x){x^=x>>>8;x^=x>>>4;return (0x6996>>>(x&15))&1;}
function mask(r,f,i){
 const j=r(16);
 if(i<4)return 1<<j;
 if(f===0)return i%3?1<<j:(1<<j)|(1<<((j+1)%16));
 if(f===1)return (1<<j)|(1<<((j+1)%16));
 if(f===2)return (1<<j)|(1<<((j+3)%16))|(1<<((j+7)%16));
 if(f===3)return (1<<j)|(1<<((j+2)%16))|(1<<((j+5)%16))|(1<<((j+11)%16));
 if(f===4)return (1<<j)|(1<<((j+1)%16))|(1<<((j+2)%16))|(1<<((j+3)%16))|(1<<((j+4)%16));
 return (1<<j)|(1<<((j+6)%16))|(1<<((j+9)%16));
}
function tasks(seed,part,gen,n){
 return Array.from({length:n},(_,j)=>{
  const r=rng(salt(seed,51,part,gen,j));
  const f=part===2?4+j%2:j%4;
  let target=r(65536);
  if(j%2){target=SCHEMAS[r(SCHEMAS.length)]; for(let m=0;m<3;m++)target^=1<<r(16);}
  return {f,target, masks:Array.from({length:16},(_,i)=>mask(r,f,i))};
 });
}
function search(task,w,seed){
 const r=rng(seed); let used=0;
 const reward=Array.from({length:3},()=>({trials:0,gain:0,hit:0,recentGain:0,recentN:0}));
 const score=x=>{used++;let v=0;for(const q of task.masks)v+=parity((x^task.target)&q)===0?1:0;return v;};
 let x=r(65536), s=score(x);
 const weights=w.map(p=>Math.round(p*1000000)); const total=weights.reduce((a,b)=>a+b,0);
 for(let i=1;i<BUDGET;i++){
  let z=r(total),op=0;
  while(z>=weights[op]){z-=weights[op];op++;}
  const j=r(16), k=r(16), motif=SCHEMAS[r(SCHEMAS.length)];
  let cand;
  if(op===0)cand=x^(1<<j);
  else if(op===1){const sh=(j&3)*4; cand=(x&~(15<<sh))|(k<<sh);}
  else {const sh=(j&1)*8; const m=255<<sh; cand=(x&~m)|(motif&m);}
  const v=score(cand), d=Math.max(0,v-s), tie=r(2);
  const a=reward[op];a.trials++;a.gain+=d;a.hit+=d>0;
  if(i>=BUDGET/2){a.recentGain+=d;a.recentN++;}
  if(v>s||(v===s&&tie===1)){x=cand;s=v;}
 }
 if(used!==BUDGET) throw Error('evaluation budget mismatch');
 return {exact:Number(x===task.target), bits:16-xorpop(x^task.target),reward,used};
}
function xorpop(x){let n=0;while(x){x&=x-1;n++;}return n;}
function adapt(previous,telemetry,rule){
 const scores=telemetry.map(o=>rule===0?(o.gain+.5)/(o.trials+2):rule===1?(o.hit+1)/(o.trials+4):(o.recentGain+.5)/(o.recentN+2));
 const normal=scores.reduce((a,b)=>a+b,0);
 return scores.map((v,i)=>.05+.85*(.5*v/normal+.5*previous[i]));
}
function execute(tasks,w,seed,part,gen){
 const sums=Array.from({length:3},()=>({trials:0,gain:0,hit:0,recentGain:0,recentN:0}));
 let exact=0,bits=0,used=0;
 tasks.forEach((t,j)=>{
  const a=search(t,w,salt(seed,82,part,gen,j));exact+=a.exact;bits+=a.bits;used+=a.used;
  a.reward.forEach((q,i)=>Object.keys(q).forEach(k=>sums[i][k]+=q[k]));
 });
 return {exact,bits,used,sums};
}
function trial(seed,arm){
 let w=[1/3,1/3,1/3], rule=0; const data=[];
 for(let g=0;g<GENERATIONS;g++){
  if(arm==='wipe'){w=[1/3,1/3,1/3];rule=0;}
  if(FROZEN[arm])w=FROZEN[arm].map(x=>x/(FROZEN[arm].reduce((a,b)=>a+b,0)));
  const parent=w.slice(), prev=rule;
  const support=execute(tasks(seed,0,g,12),w,seed,0,g);
  const candidates=[0,1,2].map(i=>adapt(w,support.sums,i));
  const dev=tasks(seed,1,g,12);
  const screen=candidates.map(c=>execute(dev,c,seed,1,g));
  const keep=execute(dev,w,seed,1,g);
  let choose=-1;
  if(arm==='recursive'||arm==='wipe'||arm==='fixedMeta'){
   const allowed=arm==='fixedMeta'?[0]:[prev,(prev+1)%3,(prev+2)%3];
   for(const i of allowed){
    const a=screen[i], b=choose<0?keep:screen[choose];
    if(a.exact*16+a.bits>b.exact*16+b.bits)choose=i;
   }
   if(choose>=0){w=candidates[choose];rule=choose;}
  }
  const audit=execute(tasks(seed,2,0,24),w,seed,2,0); // read only, never used to update
  const used=support.used+screen.reduce((t,x)=>t+x.used,0)+keep.used+audit.used;
  if(used!==BUDGET*(12+4*12+24))throw Error('arm mismatch');
  data.push({generation:g+1,parent,allocation:w.slice(),previousCreditRule:prev,creditRule:rule,accept:choose>=0,
   devKeepExact:keep.exact,devKeepBits:keep.bits,devCandidateExact:screen.map(x=>x.exact),devCandidateBits:screen.map(x=>x.bits),
   auditExact:audit.exact,auditBits:audit.bits,evaluations:used});
 }
 return {seed,arm,data};
}
function mean(x){return x.reduce((a,b)=>a+b,0)/x.length;}
function run(){
 const raw=SEEDS.flatMap(s=>ARMS.map(a=>trial(s,a)));
 const meanByArm=Object.fromEntries(ARMS.map(a=>{
  const rs=raw.filter(r=>r.arm===a);
  return [a,[0,1,2,3].map(i=>({exact:mean(rs.map(r=>r.data[i].auditExact/24)),bits:mean(rs.map(r=>r.data[i].auditBits/384))}))];
 }));
 const strongest=ARMS.slice(1).reduce((best,a)=>meanByArm[a][3].exact>meanByArm[best][3].exact?a:best);
 const p=raw.filter(r=>r.arm==='recursive'), q=raw.filter(r=>r.arm===strongest);
 const diff=p.map((r,i)=>(r.data[3].auditExact-q[i].data[3].auditExact)/24);
 const growth=mean(p.map(x=>(x.data[3].auditExact-x.data[0].auditExact)/24));
 const r=rng(9211);
 const boot=Array.from({length:10000},()=>mean(diff.map(()=>diff[r(diff.length)]))).sort((a,b)=>a-b);
 const fp=p.flatMap(v=>v.data);
 const report={meanByArm,strongest,finalDelta:mean(diff),finalPairedInterval:[boot[249],boot[9749]],growth,
  wins:diff.filter(x=>x>0).length,ties:diff.filter(x=>x===0).length,losses:diff.filter(x=>x<0).length,
  policyAccepts:fp.filter(x=>x.accept).length,ruleChanges:fp.filter(x=>x.creditRule!==x.previousCreditRule).length,
  trajectories:p.length,evaluationsPerArm:SEEDS.length*GENERATIONS*BUDGET*84,totalEvaluations:raw.flatMap(q=>q.data).reduce((n,x)=>n+x.evaluations,0)};
 report.pass=report.finalDelta>=.05&&report.finalPairedInterval[0]>0&&growth>=.02;
 return {report,raw};
}
if(typeof module!=='undefined') module.exports={run,trial,tasks,parity};

