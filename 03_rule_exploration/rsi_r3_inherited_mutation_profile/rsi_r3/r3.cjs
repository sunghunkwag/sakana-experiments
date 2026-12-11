'use strict';
const fs=require('node:fs'), assert=require('node:assert/strict');
const ARMS=['recursive','fixedMut','wipeMeta','wipeAll','frozenAll','pairRules'];
const SS=Array.from({length:48},(_,i)=>8401+i), G=4, P=8, B=160, M=64;
function rand(seed){let x=seed>>>0;return n=>{x+=0x6D2B79F5;let y=Math.imul(x^(x>>>15),x|1);y^=y+Math.imul(y^(y>>>7),y|61);return ((y^(y>>>14))>>>0)%n;};}
function mix(seed,...a){for(const x of a)seed=(Math.imul(seed^x,16777619)+1013904223)|0;return seed;}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=r(i+1);[a[i],a[j]]=[a[j],a[i]];}return a;}
function op(k,a,b){switch(k){case 0:return a&b;case 1:return a|b;case 2:return a^b;case 3:return a&(b^1);case 4:return 1^(a&b);case 5:return 1^(a|b);default:throw Error('bad op');}}
function leaf(x,k){return ((x>>(k&7))&1)^(k>>3);}
function predict(t,x){const [a,b,c,d,u,v,w]=t;return op(w,op(u,leaf(x,a),leaf(x,b)),op(v,leaf(x,c),leaf(x,d)));}
function dossier(s){
 const r=rand(mix(s,199)), perm=shuffle(Array.from({length:8},(_,i)=>i),r), fam=s%3;
 const ys=x=>{const [a,b,c,d,e]=perm.map(k=>(x>>k)&1);
   return fam===0?((a&b)^(c|d)):fam===1?((a^b)&(c|d)):(((a&b)|(a&c)|(b&c))^(d&e));};
 const b=[[],[]];for(let x=0;x<256;x++)b[ys(x)].push(x);
 const audit=[], pool=[[],[]];
 for(let y=0;y<2;y++){shuffle(b[y],r); audit.push(...b[y].slice(0,32).map(x=>[x,y]));pool[y]=b[y].slice(32);}
 assert(audit.length===64&&pool.every(g=>g.length>0));
 const seen=new Set(audit.map(p=>p[0]));
 const tr=Array.from({length:G},()=>shuffle(Array.from({length:M},(_,j)=>{const y=j%2,x=pool[y][r(pool[y].length)];assert(!seen.has(x));return [x,y^Number(r(10)===0)];}),r));
 return {fam,audit,tr,teacher:perm.slice(0,5)};
}
function init(r){return [...[0,1,2,3].map(()=>r(16)),...[0,1,2].map(()=>r(6)),3];}
function mutate(t,r,adapt){
 const o=t.slice(), uniform=r(3), gate=r(10), side=r(2), a=r(16), b=r(16), u=r(6), v=r(6), mutMeta=r(5), newMeta=r(4);
 const kind=adapt&&t[7]!==3&&gate<7?t[7]:uniform;
 if(kind===0)o[a%4]=(o[a%4]+1+b%15)%16;
 if(kind===1)o[4+side]=(o[4+side]+1+u%5)%6;
 if(kind===2){o[side*2]=a;o[side*2+1]=b;o[4+side]=u;o[6]=v;}
 if(mutMeta===0)o[7]=newMeta;
 return {o,kind};
}
function score(p,data){let n=0;for(const [x,y] of data)n+=p(x)===y;return n;}
function rank(a,b){return b.v-a.v||a.tie-b.tie;}
const pairBank=[];
for(let k=0;k<16;k++)for(let j=0;j<8;j++)for(let i=0;i<j;i++)pairBank.push([i,j,k]);
function trial(s,arm,d){
 let pool=null, fixed=null; const gens=[];
 for(let g=0;g<G;g++){
   const r=rand(mix(s,510,g)), tr=d.tr[g], audit=d.audit;
   let calls=0, pred, record={};
   const obj=f=>{calls++;return score(f,tr);};
   if(arm==='pairRules'){
     const bank=shuffle(pairBank.slice(),r).slice(0,B);
     let bv=-1, best;
     for(const v of bank){const [i,j,k]=v, f=x=>(k>>(((x>>i)&1)*2+((x>>j)&1)))&1;const z=obj(f);
       if(z>bv){bv=z;best=f;record.expr=v;}}
     pred=best;record.trainBest=bv;
   }else{
     if(g===0||arm==='wipeAll')pool=Array.from({length:P},()=>init(r));
     if(arm==='wipeMeta')pool=pool.map(x=>x.slice(0,7).concat(3));
     const ev=t=>({t,v:obj(x=>predict(t,x)),tie:r(1000000)});
     const pop=pool.map(ev).sort(rank); const changes=[0,0,0];
     const before=pop[0].t.slice();
     for(let j=P;j<B;j++){
        const par=pop[Math.min(r(P),r(P))].t;
        const m=mutate(par,r,arm==='recursive'||arm==='wipeMeta');
        changes[m.kind]++;
        pop.push(ev(m.o));pop.sort(rank);pop.pop();
     }
     pool=pop.map(e=>e.t);
     if(arm==='frozenAll'&&g===0)fixed=pool[0].slice();
     const top=fixed||pool[0];
     pred=x=>predict(top,x);
     record={expr:top.slice(),startingProfile:before[7],endingProfile:top[7],proposals:changes,trainBest:pop[0].v};
   }
   assert(calls===B);
   gens.push({...record,checks:calls*M,auditCorrect:score(pred,audit)});
 }
 return {s,arm,fam:d.fam,gens};
}
const R=[];
for(const s of SS){const d=dossier(s);for(const arm of ARMS)R.push(trial(s,arm,d));}
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const means=Object.fromEntries(ARMS.map(a=>[a,Array.from({length:G},(_,g)=>mean(R.filter(q=>q.arm===a).map(q=>q.gens[g].auditCorrect/M)))]));
const oracleMean=Object.fromEntries(ARMS.map(a=>[a,[0,1,2].map(f=>mean(R.filter(q=>q.arm===a&&q.fam===f).map(q=>q.gens[G-1].auditCorrect/M)))]));
const strong=ARMS.slice(1).reduce((b,a)=>means[a][3]>means[b][3]?a:b);
const p=R.filter(e=>e.arm==='recursive'), c=R.filter(e=>e.arm===strong);
const delta=p.map((e,i)=>(e.gens[3].auditCorrect-c[i].gens[3].auditCorrect)/M);
const random=rand(9271), boot=Array.from({length:10000},()=>mean(delta.map(()=>delta[random(delta.length)]))).sort((a,b)=>a-b);
const report={means,byTeacher:oracleMean,strong,delta:mean(delta),pairedDescriptive95:[boot[249],boot[9749]],growth:means.recursive[3]-means.recursive[0],
 pairedWins:delta.filter(x=>x>0).length,pairedTies:delta.filter(x=>x===0).length,pairedLosses:delta.filter(x=>x<0).length,
 profileChanges:p.flatMap(x=>x.gens).filter(x=>x.startingProfile!==x.endingProfile).length,
 shownExprChanges:p.reduce((n,x)=>n+x.gens.slice(1).filter((z,j)=>z.expr.slice(0,7).join()!==x.gens[j].expr.slice(0,7).join()).length,0),
 rows:R.length,scoreCallsPerArm:SS.length*G*B,exampleChecksPerArm:SS.length*G*B*M,
 source:'Local deterministic synthetic calculation only.'};
report.pass=report.delta>=.05&&report.pairedDescriptive95[0]>0&&report.growth>=.03;
fs.writeFileSync(process.argv[2]||'results.json',JSON.stringify({report,raw:R},null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(report,null,2));

