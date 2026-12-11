# T53: calibration helps only when it probes the mechanism that will be used

| Mean squared error | Stable offset | Sign inversion | Mixed faithful | Mixed mismatched |
|---|---:|---:|---:|---:|
| Repeat target sensor | .95115 | 4.30205 | 2.68945 | 2.72692 |
| Null calibration | .06865 | 4.30767 | 2.38881 | 3.74500 |
| Known positive calibration | 1.68450 | .04891 | .92849 | 3.85085 |
| Same target, faithful positive calibration | 1.68450 | .04891 | .92849 | .97736 |
| No sensor correction, independent anchor | .40400 | .44599 | .49717 | .36462 |
| Fixed calibration cue with anchor fallback | .25214 | .27603 | .37447 | .47774 |
| Rule+proposal-credit carry | .23417 | .35438 | .53611 | 1.05993 |

A positive calibration identified the planted sign inversion while repeating
the same measurement did not (6/6 seeds). An extra known null was highly
useful for the offset-only mechanism, and positive calibration was not.
In late mixed tests, changing the calibration response alone, with the
sensor observation, target, and calibration noise fixed, increased the
positive-calibration error from .97736 to 3.85085. Even with faithful
calibration, this simple sign rule does not remove additive bias. Late
mismatch was present in 202/252 blind worlds. The independent anchor was
strongest among the reported deployable late baselines.

Dev 1217–19 joint hindsight headroom 53.51%, fixed Cg. Audit 1221–26
(144 support and 1,008 blind worlds). Late carry 1.05993, wipe 1.12346,
formula-only 1.28373, random 1.19983, fixed .47774. Carry vs wipe +5.65%
relative, absolute paired bootstrap CI [−.18941,+.28751]; 0/6 joint, growth
−7.00pp. No promotion, not evidence for RSI. 72/144 carry formula edits
were accepted by the proxy; 195 non-parent proposals did not beat their
parent on blind replay.

Per deployed/branch evaluation: 2 initial measures and 1 paid extra slot
(sham/discard for methods that do not use it). Offline simulation draws
all alternatives (5 observed values and one proxy per world; faithful
calibration diagnostics reuse the same draw). Actual shared calculations:
20,736 each loss/proxy, 1,728 candidate-proxy uses. Multi-recipe shadow
scoring is charged separately; it is not three measurements total for an
entire training generation. Seed 1221 byte-identical replay. Official
Sakana HEADs and six pinned blobs read-only checked, no modules executed.
