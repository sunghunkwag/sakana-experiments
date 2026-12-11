# T6 results

18 trained models, seeds [751, 752, 753, 754, 755, 756], 88,192 input positions per model. Noise is evaluated on the same marked cues and targets as each model's clean test. This is a bounded, eight-class symbolic recall exercise.

| Arm | Clean single | Noisy single | Clean overwrite | Noisy overwrite | Noisy old-class error | Noisy other-class error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reopen | 96.61% | 95.41% | 91.60% | 83.56% | 9.90% | 6.54% |
| partial | 100.00% | 99.19% | 97.30% | 96.32% | 1.95% | 1.73% |
| sham | 96.00% | 95.93% | 56.54% | 48.01% | 38.18% | 13.80% |

Partial versus reopen, noisy overwrite: +12.76 pp (descriptive seed-paired bootstrap interval +1.66 pp to +24.38 pp).

Partial versus sham, noisy overwrite: +48.31 pp (descriptive seed-paired bootstrap interval +27.18 pp to +68.82 pp).

Joint wins: 5/6. Candidate at least 65% on both noisy tasks on 6/6 seeds. Protocol verdict: **pass**.

The direct last-marker oracle verified every label but is not a learned result. This experiment evaluates an explicit-marker write rule, with no learned change to its own update algorithm and no test of broad transfer.

## Next falsification
Test whether the benefit survives when the write timing must be inferred from context rather than given as a dedicated marker. Design observably valid cues to keep the target identifiable, use an untouched context split, and compare a learned timing policy to fixed/no attenuation, matched off-cue attenuation, a simple context rule, and a visible-marker oracle. Keep the T6 constants and spent test seeds fixed, report the timing policy's misses and false writes separately, and don't interpret a timing-policy test as RSI.
