import json
from pathlib import Path
import numpy as np
p=Path('full_result/summary.json')
obj=json.loads(p.read_text()); s=obj['means']; d=obj['diag']; c=obj['contrasts']
target='tuned_full'
out=['# All-coordinate Theta audit', '',
'12 fresh paired synthetic streams, 72 steps each. Masked V-JEPA 2.1 predictor and elapsed-time CfC feature model are unchanged. All arms start at the same 3×256 head. Lower normalized MSE is better.',
'','| Writer | New first 12 | New last 12 | Old returns first 12 |',
'|---|---:|---:|---:|']
for k in ['tuned_full','raw_full','tuned_eight','dense','frozen']:
    out.append('| '+k+' | '+' | '.join(f'{s[k][f]:.6f}' for f in ['new_early','new_late','return_early'])+' |')
out+=['','## Paired new-rule comparisons','Positive relative reduction favors tuned full. Bootstrap interval is absolute error difference.','']
for k,z in c.items():
    l,u=z['paired_ci']
    out.append(f'- vs {k}: {z["relative"]:+.2%}, {z["wins"]}/12 wins, 95% bootstrap interval [{l:+.6f}, {u:+.6f}].')
out+=['',f'Gate pass: {obj["gate"]}. First returning window ratio vs dense: {s[target]["return_early"]/s["dense"]["return_early"]:.4f}.',
'', '## Was it truly full space?', 'The head is represented by 3 tokens × 128 values = 384 latent coordinates. All 384 are differentiated in each full arm; no rank mask or span is imposed. An isotropic per-step norm cap applies; Theta and backbone weights remain frozen online. The tuned raw output projection difference was trained in the earlier source-only task.',
'', '| Arm | Coordinates moved, median | Final displacement outside old 8D chart | Cap rate | Actual/target weight-step norm p5/p50/p95 | Loop seconds |','|---|---:|---:|---:|---:|---:|']
for k in ['tuned_full','raw_full','tuned_eight']:
    z=d[k]; r=z['outside_eight_chart_fraction'] if 'outside_eight_chart_fraction' in z else 0
    n='/'.join(f'{v:.3f}' for v in z['realized_over_target_norm_percentiles'])
    out.append(f'| {k} | {z["median_coordinates_moved"]:.0f} | {r:.2%} | {z["cap_rate"]:.2%} | {n} | {z["seconds"]:.2f} |')
out+=['', f'Dense loop seconds: {d["dense"]["seconds"]:.4f}; the same samples and update counts do not imply equal compute.',
'The 8D control can move many individual coordinates through an 8-dimensional span; count alone does not prove dimensional freedom. Support for full-dimensional movement is the unprojected gradient and displacement outside that span.',
'Cap usage and nonlinearity mean exact realized magnitude need not be matched, especially for the 8D control. Even exact weight-step norm would not guarantee the same induced change in predicted values. Do not interpret the rank comparison as purely causal if cap rates or effective steps differ.',
'No claim of unrestricted updating throughout the entire hybrid, meta-RL, recursive self-improvement, or AGI.']
Path('FULL_RESULTS.md').write_text('\n'.join(out)+'\n')
print('\n'.join(out))
