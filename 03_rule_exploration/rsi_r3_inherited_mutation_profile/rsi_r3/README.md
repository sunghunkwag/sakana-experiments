# R3: heritable mutation profile
A scheduled follow-up to bounded_rsi_r0_r2.zip. This protocol uses a new synthetic problem rather than repeating its spent audit. See PROTOCOL.md for model capability limits and the gate. No Sakana or other upstream code is used in this separate branch. No changes were made on GitHub.

| Arm | G1 holdout | G4 holdout |
| --- | ---: | ---: |
| Heritable mutation profile | 63.22% | 75.78% |
| Fixed mutation, keep expression population | 62.86% | 76.43% |
| Wipe mutation profile, keep expression population | 63.22% | 76.99% |
| Wipe all | 62.86% | 66.08% |
| Freeze first generation | 62.86% | 62.86% |
| Simple 2-input rules | 65.56% | 64.45% |

The inherited policy's testing gain was +12.57 percentage points across four generations, but the strongest end control was +1.20 points above it. The seed-paired bootstrap interval for inherited minus strongest control was −4.59 to +2.34 points (descriptive; strongest control selected for comparison after evaluation), paired 11 wins/18 ties/19 losses. The contender changed 77 mutation profiles relative to its generation-entry top-profile record, with 123 expression changes between successive reported winners. Retaining the candidate population was useful for fixed uniform mutation compared to resetting all state (+10.35 pp), but there is no demonstrated additive advantage for making the mutation preference heritable. The bound uses a fixed grammar and no test of broad capability or RSI. The third teacher family has a deliberate representation mismatch (five variables vs four leaves), and is not a generalization claim.

Each arm scored 30,720 candidate expressions on 64 training examples each (some repeated); no exact CPU parity claim. All 48 seeds and all six arms are in results.json, including teachers, winner genotypes and mutation counts. The exact in-process deterministic run was replayed byte for byte.

## Replay (Node.js, no packages)
```sh
sha256sum -c FROZEN.sha256
node r3.cjs replay.json
cmp results.json replay.json
```
