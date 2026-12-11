const {tasks,parity}=require('./experiment.cjs');
const assert=require('node:assert/strict'); const fs=require('node:fs');
const templates=[0x0000,0xffff,0xaaaa,0x5555,0x3333,0xcccc,0x0f0f,0xf0f0,0x00ff,0xff00];
function distance(x){let a=0;while(x){a++;x&=x-1;}return a;}
function version(rows){
 const rr=rows.map(([m,a])=>m|(a<<16));
 let rank=0;const pivots=[];
 for(let j=0;j<16;j++){
  const p=rr.findIndex((x,i)=>i>=rank&&(x&(1<<j)));
  if(p<0)continue;
  [rr[p],rr[rank]]=[rr[rank],rr[p]];
  for(let k=0;k<rr.length;k++)if(k!==rank&&(rr[k]&(1<<j)))rr[k]^=rr[rank];
  pivots.push(j);rank++;
 }
 assert(!rr.includes(65536));
 const free=Array.from({length:16},(_,i)=>i).filter(j=>!pivots.includes(j));
 const list=Array.from({length:1<<free.length},(_,idx)=>{
  let x=0;free.forEach((j,i)=>{if((idx>>i)&1)x|=1<<j;});
  pivots.forEach((j,i)=>{if(parity(rr[i]&x)!==(rr[i]>>>16))x|=1<<j;});
  return x;
 });
 return {rank,list};
}
function weight(x){return templates.reduce((a,m)=>{const d=distance(x^m);return a+(d===1?46:d===3?6:0);},0);}
const raw=[];
for(let s=8201;s<=8248;s++){
 tasks(s,2,0,24).forEach(({f,target,masks},i)=>{
  const observations=masks.map(m=>[m,parity(m&target)]);
  const {rank,list}=version(observations);
  assert(list.includes(target));assert(list.every(x=>observations.every(([m,a])=>parity(x&m)===a)));
  let best=list[0],score=weight(best);
  for(const x of list.slice(1)){const w=weight(x);if(w>score){score=w;best=x;}}
  const choose=list[(Math.imul(s+3, i+941)>>>0)%list.length];
  raw.push({s,i,f,rank,solutions:list.length,basisZero:Number(list[0]===target),uniform:Number(choose===target),whiteBoxMAP:Number(best===target)});
 });
}
const mean=(key,rows=raw)=>rows.reduce((a,x)=>a+x[key],0)/rows.length;
const group=raw.filter(x=>x.solutions>1);
const report={total:raw.length,unique:raw.length-group.length,ambiguous:group.length,enumerated:raw.reduce((a,x)=>a+x.solutions,0),meanRank:mean('rank'),
  basisZero:mean('basisZero'),uniform:mean('uniform'),whiteBoxMAP:mean('whiteBoxMAP'),
  ambiguousMemberExpectedUniform:group.reduce((a,x)=>a+1/x.solutions,0)/group.length,ambiguousMAP:mean('whiteBoxMAP',group)};
fs.writeFileSync(process.argv[2]||'results_r1.json',JSON.stringify({report,raw},null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(report,null,2));
