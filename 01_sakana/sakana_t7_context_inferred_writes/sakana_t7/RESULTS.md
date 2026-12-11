# T7 results: gate pass, attenuation promotion no-go
Six paired fresh seeds 761–766, 1,344 held-out examples per seed and arm, trained on a disjoint lag set. 12 fitted memory variants total; each has 3,625 parameters and 320 updates / 245,760 input positions. Each seed has one separately fitted 1,021-parameter gate (same updates and positions). The fit gate uses write eligibility labels; readout training uses oracle eligibility. Test inference for the learned arm uses neither.
 
| Arm | Overall recall | Accept recall | Reject recall | Old-value on accept |
| --- | ---: | ---: | ---: | ---: |
| Learned gate + partial attenuation | 99.975% | 99.950% | 100.000% | 0.025% |
| Fixed equality / visible eligibility oracle | 99.975% | 99.950% | 100.000% | 0.025% |
| Separately fitted no attenuation with equality gate | 99.764% | 99.529% | 100.000% | 0.149% |
| Same weights, remove attenuation | 93.490% | 86.979% | 100.000% | 9.945% |
| Same weights, late sham | 91.183% | 82.366% | 100.000% | 13.963% |
| Learned gate, mask selected context | 49.988% | 50.124% | 49.851% | 49.851% |
 
Learned eligibility made 0 false and 0 missed writes across 8,064 held-out decisions. With selected context removed, false and missed write rates were 50.149% and 49.851%, respectively. A causal-prefix collision audit also shows that removing either address leaves exactly a 50% optimal deterministic accuracy ceiling for this balanced fixture. Paired-both final recall was 99.950%; quartet-all recall was 99.901%. The learned gate transferred in 6/6 seeds.
 
Partial attenuation compared with separately fitted no attenuation: +0.211 pp (descriptive 95% paired bootstrap +0.062 to +0.384 pp; four wins, two ties). Same-weight late sham gap +8.792 pp (+5.977 to +11.471 pp); removal of attenuation on the same weights +6.486 pp (+4.154 to +8.693 pp). Acute intervention is not interchangeable with comparing two independently fitted architectures. With gold eligibility the comparator already nearly saturates the task, and the threshold for keeping attenuation was not met. No evidence of broad transfer, autonomous rule discovery, or recursive improvement.
 
Upstream checkout HEADs and all six imported source blobs were verified before running each seed. Details and exact counts are in raw/ and summary.json. Run with the pinned official repositories and CPU PyTorch to reproduce.
