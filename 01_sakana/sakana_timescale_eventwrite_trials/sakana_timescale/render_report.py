import json
from pathlib import Path
def p(v): return f"{v*100:.2f}%"
def signed(v): return f"{v*100:+.2f} pp"

def render(path,heading):
    d=json.loads(Path(path).read_text())
    a=d['candidate']; base=d['clean_baseline']
    print(f"## {heading} — {'GO' if d['go'] else 'NO-GO'}\n")
    print(f"{d['models']} trained models; seeds {d['seeds'][0]}–{d['seeds'][-1]}.")
    print("\n| Arm | Clean | Distractors | Clean minus distractors |")
    print("| --- | ---: | ---: | ---: |")
    for n, v in d['accuracy'].items():
        print(f"| {n} | {p(v['clean'])} | {p(v['noise'])} | {signed(d['clean_minus_noisy'][n])} |")
    print(f'\nCandidate: {a}. Joint seed wins: {d["joint_wins"]}/6. Clean vs {base}: {signed(d["clean_delta"]["mean"])}. Paired noisy differences:')
    for b,e in d['primary_deltas'].items():
        lo,hi=e['bootstrap95']; print(f"- {a} minus {b}: {signed(e['mean'])}; 95% descriptive paired seed-bootstrap interval [{signed(lo)}, {signed(hi)}].")
    print()
print("# T1–T2 outcome\n\nBoth studies test benchmark-bounded mechanisms, not a singularity or autonomous self-improvement. Candidate and contrasts were fixed before each stage. The stage-two hypothesis used stage-one results, but fresh seeds and an altered task. Intervals with only six paired seeds are descriptive; no across-stage pooling.\n")
render("summary.json","T1 time-scale separation")
render("summary_t2.json","T2 event-aligned write")
