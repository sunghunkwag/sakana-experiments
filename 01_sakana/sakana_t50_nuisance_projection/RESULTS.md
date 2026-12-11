# T50: filtering is useful if the reference isolates a real nuisance
Actual scheduled slot: 2026-12-11 00:00 KST. Independent timing in the two
unlabeled reference batches is part of a controlled synthetic fixture, not an
assumption of intervention identification in real data.

| Metric (normalized squared error, smaller is better) | Aligned | Distributed | Distorted | Shared signal |
|---|---:|---:|---:|---:|
| No update | 1.000 | 1.000 | 1.000 | 1.000 |
| Full noisy update | 3.546 | 3.410 | 3.003 | 2.916 |
| Project with A | .200 | 1.286 | 2.722 | 2.356 |
| Equal-step-norm scalar (A) | .994 | 1.778 | 2.380 | 2.097 |
| Matched-rank random projection | 2.900 | 2.836 | 2.437 | 2.201 |
| A then B (dev fixed) | .512 | .216 | 1.512 | 2.431 |
| Joint eigenbasis | 1.366 | .385 | 1.889 | 2.369 |
| Carry expression + mutation credit | .538 | .611 | 1.909 | 2.320 |
| Carry expression only | .590 | .724 | 1.971 | 2.319 |
| Wipe | .964 | .812 | 2.024 | 2.507 |
| Random proposal | .694 | .713 | 1.898 | 2.311 |
| True nuisance-subspace diagnostic | .160 | .149 | .238 | .750 |

Development 1187–1189: the all-rule hindsight diagnostic had 12.65% headroom
over the dev-fixed AB; audit 1191–1196 was opened under the preregistered gate.
A passed the aligned directional test, 6/6 seed wins versus both norm-matched
scalar shrinkage and matched-rank random. For two distributed nuisance sources,
the simple A→B composition did better than the learned rule. With overlap and
shifted references in the final phase, no-update beat every deployable tested
arm. Distorted and shared phases also vary nuisance orientation, signal
overlap and bias in the proxy, so the drop is not isolated to any one factor.
The oracle knows the true nuisance and is not an implementable comparator.

Carrying mutation credit beat wipe by 7.45% late (absolute paired 95% bootstrap
interval [.1140,.2695]), but was effectively tied with carrying only the
formula and lost to random proposal. 3/6 joint seed wins and change in
carry-over-wipe gain −36.78 percentage points. Promotion rule failed. Carry
changed formula 77/144 times, with 172 non-parent candidates that did not
beat their starting rule on blinded replay. These are measured bad proposals,
not exceptions or failed script executions. Wipe/random compare their
proposals to identity, so bad-proposal counts across arms are not apples to
apples.

Audit: 1,152 worlds (144 support and 1,008 blinded replay), 55,296 unlabeled
reference draws. Shared offline computation evaluates 19 objective values
and 19 proxy values per world (21,888 each total, including 19,152 blind
objective values). Each of four adaptive arms consumes exactly three proxy
rule scores per generation, 1,728 score uses, with reuse across arms.
Diagnostic truth never selects a deployed rule. Exact byte replay seed 1191.
The official two Sakana HEADs and six source blob pins were verified read-only;
no Sakana model modules ran. This is bounded local NumPy research, not RSI or
evidence of AGI.
