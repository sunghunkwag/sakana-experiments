# T16: Retaining improvement experience did not clear the gate
 
| Arm | Early 12 tasks, per-key | Late 12 tasks, per-key | Late full history |
| --- | ---: | ---: | ---: |
| Stock, no improvement trials | 76.13% | 80.14% | 41.13% |
| Carry validation outcomes | 82.34% | 84.91% | 55.35% |
| Same controller, wipe between tasks | 82.14% | 84.68% | 54.93% |
| Best frozen pair selected on development | 81.90% | 84.57% | 54.67% |
 
The late carry comparisons were +0.23 pp over wipe (six-seed descriptive bootstrap −0.016 to +0.477 pp; 4/6 wins) and +0.34 pp over frozen (+0.073 to +0.601 pp; 4/6). Only 3/6 seeds won jointly; minimum +2 pp not achieved. The late-minus-early change in the carry advantage over wipe was +0.033 pp (−0.146 to +0.233 pp; 3/6 positive), not evidence of growth. Easy/hard task mixtures changed across windows, so absolute accuracy trends are not evidence of improvement.
 
All three policies made 432 validation trials across six seeds, of which 121 carry, 113 wipe, 109 frozen were nonpositive. Carry, wipe and frozen consumed respectively 5,878,848, 5,944,128 and 5,993,728 candidate-score evaluations including final deployment when a candidate was chosen. They have equal call limits, not identical achieved work: stock fallback saves deployment rescoring. Illustrative marginal CPU mean (only two trial scorers plus deployed scorer, excluding shared candidates) 2.22, 2.44, and 2.41 ms per task in concurrent precomputation. All-task per-key oracle over the entire frozen menu was 83.43%, versus 82.30% carry and 81.98% frozen for the same tasks. This limited menu and task setting does not strongly separate adaptivity from a good fixed prior.
 
Verified official upstream commits and all six source blobs. The optional common decoder has 5,129 parameters and 100×32 development-training cases; the carry/wipe/frozen policies share its frozen checkpoint. No persistent neural or solver changes during the test. Six fresh seeds 851–856 and 36 held-out tasks each. Not a test of open-ended recursive improvement.
