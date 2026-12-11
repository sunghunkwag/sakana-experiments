# T15: A useful question beat random, but missed the stronger advancement gate
Six paired fresh seed sets 841–846, 320 histories per load, rail and precision. Same candidate pool and minimum state-error reranker; each query policy accepts one bit from the synthetic event log after choosing its event/bit. Scores average both rails and 4/5-key tasks.
 
| Read policy | .25 all keys | .50 all keys | .50 per key |
| --- | ---: | ---: | ---: |
| No question | 78.57% | 59.30% | 86.95% |
| Random one bit | 80.71% | 60.89% | 87.78% |
| Latest-event low bit | 79.05% | 59.91% | 87.52% |
| Balanced posterior split | 87.75% | 65.44% | 89.58% |
| Expected joint correctness | 88.95% | 66.82% | 89.90% |
| CMM-derived imitation selector | 81.12% | 61.08% | 87.60% |
| Passive 8-bit digest (different budget/source) | 86.28% | 67.71% | 88.14% |
 
At .50 the expected-correctness policy gained +5.93 pp vs random (descriptive paired 95% interval +5.57 to +6.30), +6.91 pp vs latest, and +1.38 pp vs balanced split (+1.07 to +1.68); 6/6 wins vs each, but not the minimum +2 pp over the strongest one-bit control. Not promoted. It repaired 7.54% of all histories and spoiled 0.01% relative to no question on the coarse grid. No empty filtered set occurred for tested one-bit policies. Correct final values were in the pool in 92.27% of coarse cases; conditional all-keys accuracy of the expected-correctness policy was 70.62%. The same comparator scores must not be equated with T14's different seed set and proposal tie convention.
 
Simulated compute mean about 0.295 ms per history to construct candidates and score the deterministic question, 0.010 ms to fetch and incorporate the local one-bit response (excluding real source latency, synthetic source only, six concurrent processes). The CMM-derived control uses the pinned official components, fixed plastic feedback off, 4,774 parameters and 100×32 training examples. Verified both upstream heads and the six source hashes. No experiment established general competence, autonomous strategy improvement, or a singularity jump.
