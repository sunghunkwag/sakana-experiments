const {run}=require('./experiment.cjs');
const fs=require('node:fs');
const start=process.hrtime.bigint();const out=run();
fs.writeFileSync(process.argv[2]||'results.json',JSON.stringify(out,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(out.report,null,2));
console.error('Wall seconds:',Number(process.hrtime.bigint()-start)/1e9);
