# T9: Adding key/value structure worked; adding the neural residual did not
 
| Arm | 3 keys | 4 keys | 5 keys | 4/5 macro |
| --- | ---: | ---: | ---: | ---: |
| Explicit binding + trained CMM residual | 91.67% | 79.96% | 72.74% | 76.35% |
| Same budget, unbound + trained residual | 43.62% | 37.81% | 35.10% | 36.46% |
| Scrambled-address binding + trained residual | 31.47% | 28.64% | 25.68% | 27.16% |
| Trained binding model, scramble only at test | 28.75% | 27.55% | 23.57% | 25.56% |
| Fixed binding, no CMM residual | 95.38% | 82.86% | 76.21% | 79.54% |
| Last write | 40.43% | 34.08% | 29.92% | 32.00% |
| Exact latest-value dictionary | 100% | 100% | 100% | 100% |

On the same held-out 4/5-key histories, binding beat the independently fitted unbound model by +39.89 pp (paired descriptive bootstrap 95% +38.93 to +40.90 pp) and scrambled by +49.19 pp (+47.68 to +50.46 pp), both in 6/6 seeds. The bound neural hybrid was worse than the no-neural rule by −3.19 pp (−4.19 to −2.19 pp), losing in every seed. General capability, autonomy, and cross-task transfer were not measured. Only supplied binding passes the prespecified gate; the CMM residual is not promoted. T9 added 32 fixed state coordinates to all fitted arms, and differs from T8 in data and architecture, so use matched comparisons within T9.

Five-key fixed binding handled overwritten keys at 94.24% but unchanged keys at 64.19%; all five queries in the same history were correct in only 22.66% of cases. Hybrid figures were 94.01%, 58.56%, and 16.37%, respectively. The next candidate should change the update mechanism to protect existing associations while replacing a targeted key. The overwritten/unchanged comparison is descriptive because overwritten events are newer by construction.

Six fresh seed pairs (781–786), 18 fitted models with 5,129 parameters each, 320 updates/245,760 input positions per fit. Both official Sakana repo HEADs and six source blobs matched the pins at every seed. Every held-out load has 512 histories. The no-neural binding uses the same 4×8 state and fixed projection, with no memory dictionary supplied.
