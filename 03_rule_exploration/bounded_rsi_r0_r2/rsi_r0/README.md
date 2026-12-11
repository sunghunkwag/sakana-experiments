# Bounded R0–R2 research checkpoint
On a synthetic Boolean target, tried three different mechanisms: inherited mutation-policy/credit-rule selection, exact algebraic inference, and active selection of observations. Only R0 is a limited recursive policy experiment. It uses a fixed hand-designed operator and credit-rule search space. R1 and R2 isolate why its performance was poor. They are not successive improvements of the same system and not evidence of general intelligence. None of these three branches runs Sakana AI modules; the separate scheduled CMM/CTM branch is unchanged.

- R0: 48 paired seed trajectories, 4 generations, 7 arms, 5,419,008 objective evaluations (matched per arm). Test reconstruction 0.52% → 0.61%; best static exact control 0.69%. G4 delta −0.087 pp (descriptive paired percentile 95% interval −0.694 to +0.521 pp). Policy accepted 136 times, credit formula switched 89 times, but the audit gate failed. Equivalent numbers were reproduced byte-for-byte.
- R1: all 1,152 fresh passive tasks had more than one solution consistent with the available observations; mean rank 12.06/16. A structural prior supplied from the generator yielded 34.03% exact, a uniform consistent solution 10.07%. The added prior is neither induced nor generally available. This contrasts mechanisms on a fresh split, not matched-compute head-to-head against R0.
- R2: on 1,152 further fresh tasks, allowed mask selection changed the setting. At exactly 16 observations per case, random passive selection got 67.36%, rank-greedy 100%, but fixed rotation-first also got 100%. Thus changing which questions are asked mattered, not flexibility of the controller on this toy. The greedy arm used extra arithmetic scans; same queries, not same wall/FLOP budget.

## Replay
Use Node.js, no dependencies. In a new directory use:
```sh
sha256sum -c FROZEN.sha256
sha256sum -c FROZEN_R1.sha256
sha256sum -c FROZEN_R2.sha256
node run.cjs replay_r0.json
node r1.cjs replay_r1.json
node r2.cjs replay_r2.json
cmp results.json replay_r0.json
cmp results_r1.json replay_r1.json
cmp results_r2.json replay_r2.json
```
The included protocol records were frozen locally before each run. R1 and R2 were motivated by prior results and used fresh data. Synthetic families are not external benchmarks. Never use these spent audit seed ranges to tune a future candidate.
