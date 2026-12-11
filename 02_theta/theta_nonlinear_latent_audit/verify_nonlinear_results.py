import json
from pathlib import Path
import numpy as np
r=Path('nonlinear_result')
a=json.loads((r/'raw.json').read_text())
s=json.loads((r/'summary.json').read_text())
assert s['seeds']==list(range(5311,5323))
for k,d in a.items():
    assert len(d)==5
    for col,v in d.items():
        assert len(v)==12 and np.isfinite(v).all()
        assert abs(np.mean(v)-s['means'][k][col])<1e-12
for k,c in s['contrasts'].items():
    assert c['wins']==sum(x<y for x,y in zip(a['tuned_exact']['new_early'],a[k]['new_early']))
for k in ('raw_exact','tuned_exact'):
    d=s['diag'][k]
    assert d['online_decoder_calls']==72
    assert d['gradient_checks'][0][1]>.98
    assert min(g[2] for g in d['gradient_checks'])>0
    assert d['mean_exact_minus_tangent'][0]>0
assert s['diag']['dense']['online_decoder_calls']==0 if 'online_decoder_calls' in s['diag']['dense'] else True
print('Verified audit stream counts, raw means and paired wins; 72 online decode/backprop steps per checkpoint, near-aligned initial gradients and nonzero departure from tangent.')
