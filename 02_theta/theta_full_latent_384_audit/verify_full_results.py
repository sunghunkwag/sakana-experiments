import json
from pathlib import Path
import numpy as np
r=Path('full_result')
s=json.loads((r/'summary.json').read_text())
a=json.loads((r/'raw.json').read_text())
assert s['seeds']==list(range(5411,5423))
for tag, phases in a.items():
    assert len(phases)==5
    for p,v in phases.items():
        assert len(v)==12 and np.isfinite(v).all()
        assert abs(np.mean(v)-s['means'][tag][p])<1e-12
for tag in ('raw_full','tuned_full','tuned_eight'):
    d=s['diag'][tag]
    assert d['shape']==[3,128] and d['online_backward_calls']==72
    assert d['decoded_calls_total']==145
    if tag!='tuned_eight':
       assert d['median_coordinates_moved']>=380 and d['outside_eight_chart_fraction']>.01
for k,x in s['contrasts'].items():
    assert x['wins']==sum(a<b for a,b in zip(a['tuned_full']['new_early'],a[k]['new_early']))
print('Audit verified: raw paired counts, means, wins, 72 exact gradients and 145 decoder forwards per Theta arm, and full-space displacement outside the eight-dimensional chart.')
