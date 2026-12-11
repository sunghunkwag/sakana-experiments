import collections,json,random,sys
from pathlib import Path
files=sorted(Path(sys.argv[1]).glob('[0-9]*.json'))
assert files
runs=[json.loads(f.read_text()) for f in files]
modes=list(runs[0]['trace'][0]['arms'])
ref=modes[0]
mean=lambda x:sum(x)/len(x)
def rate(rows,m,k=0):
    return 100*mean([r['stock'][k] if m=='stock' else r['hindsight'] if m=='hindsight' else r['arms'][m]['acc'][k] for r in rows])
out={}
tr=[r['trace'] for r in runs]
for sl,n in [(slice(None),'all'),(slice(0,12),'early'),(slice(-12,None),'late')]:
    out[n]={m:[mean([rate(rows[sl],m,k) for rows in tr]) for k in range(1 if m=='hindsight' else 2)] for m in ['stock',*modes,'hindsight']}
if not runs[0]['pilot']:
    def boot(x):
        rr=random.Random(9171)
        vals=sorted(mean(rr.choices(x,k=len(x))) for i in range(10000))
        return [mean(x),vals[250],vals[9749],x]
    out['paired']={}
    for m in modes[1:]:
        a=[rate(x[-12:],ref)-rate(x[-12:],m) for x in tr]
        b=[rate(x[:12],ref)-rate(x[:12],m) for x in tr]
        out['paired'][m]={'late':boot(a),'growth':boot([i-j for i,j in zip(a,b)])}
    out['joint_wins']=sum(all(rate(x[-12:],ref)>rate(x[-12:],m) for m in modes[1:]) for x in tr)
rows=[r for a in tr for r in a]
out['confusion']=[[sum(r['kind']==i and r['context']==c for r in rows) for c in range(3)] for i in range(3 if runs[0]['pilot'] else 6)]
out['ledger']={m:{k:sum(r['arms'][m][k] for r in rows) for k in ['failed','candidate_scores','cmm_sequences','common_diagnostic_examples']} for m in modes}
out['trials_per_arm']=2*len(rows)
out['seed_ids']=[r['seed'] for r in runs]
print(json.dumps(out,indent=2))
