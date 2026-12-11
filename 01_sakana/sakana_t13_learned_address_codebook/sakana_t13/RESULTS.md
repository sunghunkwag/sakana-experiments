# T13: Better than the old signed frame, not robust to the strongest comparison
 
All-key success on 4/5-key held-out histories, averaging two fixed writing rules, 512 histories per stratum, six paired seeds:
 
| Codebook / control | .25 grid | .50 grid (unseen) |
| --- | ---: | ---: |
| Task-optimized frame | 71.76% | 52.04% |
| Original sign frame | 66.18% | 49.33% |
| Fixed union of two orthonormal bases | 68.86% | 52.89% |
| Geometry-only optimized frame | 70.24% | 51.61% |
| Wrong table at the trained-frame reader | 0.86% | 0.67% |
| Matched-input neural reader on trained frame | 0.32% | 0.29% |
 
On the primary .50 grid, learned vs signed +2.72 pp (95% descriptive paired bootstrap +2.08 to +3.29; 6/6 wins); learned vs fixed two-basis −0.85 pp (−1.90 to +0.11; 1/6); learned vs geometry alone +0.43 pp (−0.82 to +1.58; 4/6). The primary +3 pp / 5-of-6 gate failed. At .25, learned was +2.91 pp over the two-basis comparator (6/6 seeds); its performance order does not transfer to the rougher grid.
 
On .50 the learned frame solved 88.55% of updated and 84.20% of untouched keys; the two-basis comparator 86.40% and 87.04%, respectively. The worst pairwise overlap actually increased from .500 to .609 for the task-optimized frame; geometry-only minimized it to .436. Accuracy changes do not establish reduced universal interference. The downstream read used the same solver and bit budget. The trained CMM/CTM reference retained the verified upstream modules but was not competitive under its training budget. There is no claimed increase in mechanism-independent capabilities.
