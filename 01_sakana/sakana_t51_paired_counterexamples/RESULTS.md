# T51: valid condition pairing cancels nuisance; invalid pairs poison targets
Local six-dimensional one-step quadratic, lower mean normalized loss is
better. Rows cross latent-target preservation and nuisance gain drift.

| Conditions | Factual only | Mismatched pair | Strict paired mean | Metadata+reject | Validity oracle | Rule+credit carry |
|---|---:|---:|---:|---:|---:|---:|
| No drift, valid | 1.12970 | 1.01724 | .02593 | .09295 | .02593 | .05842 |
| No drift, sometimes invalid | 1.10632 | 1.14759 | .77521 | .70231 | .42918 | .86141 |
| Drift, valid | 1.14212 | .89043 | .09942 | .22962 | .09942 | .14636 |
| Drift, sometimes invalid | 1.08231 | .85263 | .83844 | .78706 | .50388 | .89687 |

In this fixture the unconditionally symmetric estimator is much more sensitive
to invalid pairings than gain drift with valid pairs. This baseline ignores
metadata. In invalid conditions the imperfect metadata rule sometimes rejected
too many and sometimes accepted wrong pairs, but its mean .78706 under joint
shift was better than the learned .89687. Oracle uses hidden validity, not
available to learners. Metadata precision and proxy bias also differ between
the valid and sometimes-invalid regimes, so avoid attributing adaptive or
metadata-arm differences to validity alone.

Dev 1197–1199 showed 23.84% hindsight headroom, fixed strict mean (Sp).
Fresh 1201–1206, 6/6 paired wins for aligned condition, narrow gate passes.
Late carry .89687, wipe .90374, formula-only .86560, random proposal .93485,
fixed Sp .83844. Carry vs wipe +.76% relative (paired absolute error reduction
95% bootstrap interval [−.07438,+.08141]); 2/6 joint wins, growth −12.35pp.
No promotion. 66/144 expression edits were accepted by proxy; 179 non-parent
proposals did not beat their parent on blind replay. A single support world
per generation scores admissible candidates. It contains a noisy and
occasionally biased proxy, not clean targets.

Cost: 1,152 worlds (144 support, 1,008 replay), 6,912 synthetic observation
reads including sham mates, 21,888 shared objective and 21,888 shared proxy
calculations, 1,728 used candidate-proxy scores. In the two invalid cells,
316 and 318 invalid pairs among 504 blind pairs per cell. Seed 1201 replay
byte-identical. Both official Sakana HEADs and six pinned blobs checked
read-only, no upstream module executed. No claim of recursion or AGI.
