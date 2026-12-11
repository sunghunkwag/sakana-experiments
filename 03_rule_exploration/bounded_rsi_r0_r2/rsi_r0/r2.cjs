const {tasks,parity}=require('./experiment.cjs');
const fs=require('node:fs'), assert=require('node:assert/strict');
function rot(bits,j){return bits.reduce((a,k)=>a|(1<<((k+j)%16)),0);}
function rv(seed){let x=seed|0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n;};}
function add(b,m){for(let j=15;j>=0;j--)if(m&(1<<j)){if(b[j])m^=b[j];else{b[j]=m;return 1;}}return 0;}
function fit(set,target){
  const b=Array(16).fill(0);let rank=0;
  for(let m of set){let y=parity(m&target);
    for(let j=15;j>=0;j--)if(m&(1<<j)){
      if(b[j]){m^=b[j]&65535;y^=b[j]>>>16;}
      else{b[j]=m|(y<<16);rank++;break;}
    }
    if(!m)assert(y===0);
  }
  let x=0;for(let i=0;i<16;i++)if(b[i]&&parity((b[i]&65535)&x)!==(b[i]>>>16))x|=1<<i;
  assert(set.every(v=>parity(v&(target^x))===0));return {rank,exact:Number(x===target)};
}
let raw=[];
for(let s=8301;s<=8348;s++)tasks(s,2,0,24).forEach((t,i)=>{
  const family=Array.from({length:16},(_,j)=>rot(t.f===4?[0,1,2,3,4]:[0,6,9],j));
  const all=[...new Set([...family,...t.masks.slice(0,4)])];
  const r=rv((s*997+i*101)|0), order=all.slice();
  for(let j=order.length-1;j>0;j--){const k=r(j+1);[order[j],order[k]]=[order[k],order[j]];}
  const b=Array(16).fill(0), active=[], dependent=[];
  for(const x of order){if(add(b,x))active.push(x);else dependent.push(x);}
  const choices={passive:order.slice(0,16),greedy:[...active,...dependent].slice(0,16),fixed:family};
  const result=Object.fromEntries(Object.entries(choices).map(([name,xs])=>{assert(new Set(xs).size===16);return [name,{...fit(xs,t.target),queries:xs.length}];}));
  raw.push({s,i,f:t.f,scan:order.length,result});
});
const report=Object.fromEntries(['passive','greedy','fixed'].map(m=>[m,{exact:raw.filter(r=>r.result[m].exact).length/raw.length,rank:raw.reduce((a,x)=>a+x.result[m].rank,0)/raw.length,queries:raw.reduce((a,x)=>a+x.result[m].queries,0)}]));
report.greedyMaskScans=raw.reduce((a,x)=>a+x.scan,0);
fs.writeFileSync(process.argv[2]||'results_r2.json',JSON.stringify({report,raw},null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(report,null,2));
