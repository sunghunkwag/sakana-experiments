# T52: after returning to A, a temporary real change and an artifact can still look identical
Timed interpolation removes linear nuisance drift more effectively than using
the earlier endpoint alone. It cannot resolve paired worlds with the same
observations but different B targets. Units are squared error, smaller better.

| Arm | Early linear | Curved | Larger shock, useful witness | Larger shock, failing witness |
|---|---:|---:|---:|---:|
| Timed bracket, no witness | .05644 | .22089 | .33287 | .47662 |
| One-sided A-before | .26381 | .42023 | .53472 | .70357 |
| Fixed midpoint | .08238 | .24254 | .35576 | .50072 |
| Mismatched future anchor | .40895 | .55913 | .66795 | .87193 |
| Timed bracket, full witness | .04508 | .22457 | .10792 | .76651 |
| Timed bracket, clipped witness (dev fixed) | .04413 | .21975 | .14538 | .52007 |
| Carry equation and edit credit | .08566 | .29598 | .20859 | .53650 |
| True signed shift oracle | .02404 | .18849 | .03037 | .17412 |
| Identical-input lower bound (no witness) | .03240 | .03240 | .30250 | .30250 |

In both labels A-before, B, A-after are identical by construction. For two
balanced targets y and y+s any single decoded value incurs average squared
error at least ||s||²/4. Checked in each twin. A return to the initial
condition is not proof that a change at B was an artifact. The separate
witness reports a synthetic signed shift with noise; it is not known ground
truth, unlike the oracle. In the late phase adding the unreliable witness
made errors worse than ignoring it, and clipping helped relative to trusting
it unconditionally but not relative to ignoring it. Background curvature,
shock size and witness reliability differ across phases; only comparisons
within a phase hold the world fixed. No inference that one shift explains
the entire cross-phase difference.

Dev seeds 1207–09, hindsight +10.77% vs the dev-fixed clipped witness; audit
1211–16. The aligned gate passes with 6/6 paired seed wins. Carry .53650
lost late to wipe .51352, formula-only .53087, and fixed .52007, beat random
.61076; 0/6 joint, growth −5.97 pp, no promotion. 91/144 proxy-selected edits,
183 non-parent proposals no better than parent on blind replay.
1,152 twin configurations (144 support and 1,008 replay), or 2,304 cases;
11,520 allocated observation exposures counting shared inputs for both twins
(6,912 unique vectors: four shared observations and two independent witnesses
per twin configuration). 34,560 actual shared exact-score computations and
34,560 proxy-score computations; 1,728 consumed candidate scores.
Official upstream HEADs and six retained pins checked read-only; no official
Sakana modules executed. Seed 1211 byte exact. No inference of RSI/AGI.
