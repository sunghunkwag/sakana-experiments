import json
from pathlib import Path
s=json.loads(Path('summary.json').read_text())
p=lambda v:f'{100*v:.2f}%'
pp=lambda v:f'{100*v:+.2f} pp'
print('# T6 results\n')
print(f"{s['models']} trained models, seeds {s['seeds']}, {s['training_token_positions']:,} input positions per model. Noise is evaluated on the same marked cues and targets as each model's clean test. This is a bounded, eight-class symbolic recall exercise.\n")
print('| Arm | Clean single | Noisy single | Clean overwrite | Noisy overwrite | Noisy old-class error | Noisy other-class error |')
print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
for a,m in s['mean'].items():
    print('| '+a+' | '+' | '.join(p(m[k]) for k in ('single_clean_correct','single_noisy_correct','double_clean_correct','double_noisy_correct','double_noisy_old','double_noisy_other'))+' |')
for a, ds in s['paired_vs'].items():
    e=ds['double_noisy_correct']; lo,hi=e['interval95']
    print(f"\nPartial versus {a}, noisy overwrite: {pp(e['mean'])} (descriptive seed-paired bootstrap interval {pp(lo)} to {pp(hi)}).")
print(f"\nJoint wins: {s['joint_wins']}/6. Candidate at least 65% on both noisy tasks on {s['joint_seed_threshold_count']}/6 seeds. Protocol verdict: **{'pass' if s['gate'] else 'no-go'}**.")
print('\nThe direct last-marker oracle verified every label but is not a learned result. This experiment evaluates an explicit-marker write rule, with no learned change to its own update algorithm and no test of broad transfer.')
