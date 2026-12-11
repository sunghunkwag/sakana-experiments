# T10: Accurate overwrite, not preserved neighboring memories
 
Evaluation metrics below are the average across 4 and 5 keys, using fresh test histories. The same queries and histories are compared across arms per seed.
 
| Rule | Overall | Overwritten keys | Untouched keys | All keys correct |
| --- | ---: | ---: | ---: | ---: |
| Local error correction | 80.43% | 86.39% | 75.74% | 35.50% |
| Global 0.8 decay | 80.33% | 82.19% | 78.99% | 34.81% |
| No decay; additions only | 71.61% | 48.02% | 91.03% | 18.48% |
| Wrong-address subtraction | 67.60% | 71.33% | 64.79% | 9.39% |
| Local correction + trained CMM residual | 80.58% | 86.21% | 76.13% | 35.33% |
| Global decay + trained CMM residual | 77.69% | 80.65% | 75.43% | 29.23% |
| Exact latest-value dictionary | 100% | 100% | 100% | 100% |
 
Local versus global overall: +0.093 pp (descriptive paired 95% interval −0.044 to +0.201 pp). Overwritten-key gain +4.19 pp, unchanged-key change −3.24 pp (all six seeds worse on untouched keys). Old-answer rate among overwritten keys fell from 12.35% to 1.86% but an already-correct unrelated key turned wrong on 10.58% of related before/after opportunities (global: 9.03%); this denominator is restricted to other present keys read correctly before the overwrite. This rules out the preregistered memory-preservation promotion claim under the tested conditions. Neural improvement over fixed delta was +0.155 pp and failed its +5 pp threshold. Neither tested change is promoted. The delta rule improved fresh overwrites without overcoming interference in the same 32-coordinate binding state.
 
T10 uses an interleaved fixture, not the earlier T9 chronology. Conclusions are within T10; exact first/last write order and latest labels were independently verified from observable marked inputs. Six fresh paired seeds 791–796, 12 fitted neural models (5,129 parameters each, 280 updates, 215,040 training input positions), fixed rule controls using no neural weights. Official Sakana pins and six source blobs verified at runtime. Outcomes are a synthetic memory result, not recursive self-improvement.
