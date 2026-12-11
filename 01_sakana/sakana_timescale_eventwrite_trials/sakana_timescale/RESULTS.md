# T1–T2 outcome

Both studies test benchmark-bounded mechanisms, not a singularity or autonomous self-improvement. Candidate and contrasts were fixed before each stage. The stage-two hypothesis used stage-one results, but fresh seeds and an altered task. Intervals with only six paired seeds are descriptive; no across-stage pooling.

## T1 time-scale separation — NO-GO

36 trained models; seeds 701–706.

| Arm | Clean | Distractors | Clean minus distractors |
| --- | ---: | ---: | ---: |
| RR11 | 44.53% | 36.23% | +8.30 pp |
| RRq1 | 42.84% | 37.40% | +5.44 pp |
| RR1q | 46.22% | 37.53% | +8.69 pp |
| RRqq | 44.95% | 39.84% | +5.11 pp |
| MEM1 | 46.06% | 33.98% | +12.08 pp |
| MEMq | 45.80% | 41.31% | +4.49 pp |

Candidate: RRq1. Joint seed wins: 1/6. Clean vs RR11: -1.69 pp. Paired noisy differences:
- RRq1 minus MEM1: +3.42 pp; 95% descriptive paired seed-bootstrap interval [-7.39 pp, +14.55 pp].
- RRq1 minus MEMq: -3.91 pp; 95% descriptive paired seed-bootstrap interval [-17.22 pp, +7.75 pp].
- RRq1 minus RR11: +1.17 pp; 95% descriptive paired seed-bootstrap interval [-6.45 pp, +8.79 pp].
- RRq1 minus RR1q: -0.13 pp; 95% descriptive paired seed-bootstrap interval [-14.23 pp, +10.61 pp].
- RRq1 minus RRqq: -2.44 pp; 95% descriptive paired seed-bootstrap interval [-14.84 pp, +8.50 pp].

## T2 event-aligned write — NO-GO

36 trained models; seeds 711–716.

| Arm | Clean | Distractors | Clean minus distractors |
| --- | ---: | ---: | ---: |
| MEMevent | 11.98% | 13.25% | -1.27 pp |
| MEMsham | 13.74% | 13.67% | +0.07 pp |
| MEMfixed | 13.93% | 13.67% | +0.26 pp |
| RRevent | 14.45% | 14.26% | +0.20 pp |
| RRsham | 16.21% | 15.72% | +0.49 pp |
| RRfixed | 12.27% | 14.06% | -1.79 pp |

Candidate: MEMevent. Joint seed wins: 1/6. Clean vs MEMfixed: -1.95 pp. Paired noisy differences:
- MEMevent minus MEMfixed: -0.42 pp; 95% descriptive paired seed-bootstrap interval [-1.82 pp, +0.55 pp].
- MEMevent minus MEMsham: -0.42 pp; 95% descriptive paired seed-bootstrap interval [-1.63 pp, +0.33 pp].
- MEMevent minus RRevent: -1.01 pp; 95% descriptive paired seed-bootstrap interval [-4.52 pp, +1.04 pp].
- MEMevent minus RRfixed: -0.81 pp; 95% descriptive paired seed-bootstrap interval [-2.57 pp, +0.65 pp].
- MEMevent minus RRsham: -2.47 pp; 95% descriptive paired seed-bootstrap interval [-6.74 pp, +0.03 pp].

## T2 floor diagnosis — exploratory, reused seeds 711–713

Eighteen retrainings with unchanged training. For clean random-cue tests, at nominal delay 4 the six arms range from 19.27% to 23.70% (eight-way chance: 12.50%); the event-aligned memory candidate is 21.61% at 4, 22.40% at 12, 17.45% at 16, 15.62% at 32, and 15.89% at 48. Fixing the cue at the first position does not restore strong performance. This changes the effective cue–query distance as well as position. The low nominal short-delay performance under this task setup makes the long-delay stress test a poor discriminator of write rules. The next useful experiment is a learning-curve/curriculum check and a predefined minimum in-distribution accuracy before testing OOD robustness.

Same-config reruns reproduced T1 seed 701 and T2 seed 711 exactly on all accuracy, update and parameter outputs. Times excluded. These are not independent confirmation seeds.
