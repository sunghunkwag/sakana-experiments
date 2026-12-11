T50 scheduled December 11 00:00 KST (actual 15:00 UTC wake).
Unlike T49's yes/no decision on the entire update, replace the actual update
equation by compositions of residual-reference projections onto nuisance axes.
Two time-separated unlabeled reference pools; never use hidden oracle targets.
Operator grammar: I, A, B, a, b, AA/AB/BA/BB and mixed order (no repeated
channel), where uppercase removes its reference subspace and lowercase retains
half in it. Permit sum-covariance and shared-intersection fixed diagnostics.
A rule proposes its parent, a one-edit child, and one unrestricted proposal;
both adaptation and relative ranking use independent support observations, then
each accepted candidate is audited on seven additional unseen conditions.
The learner can inherit a formula and discounted mutation credit; rewards use
only an independently drawn noisy objective proxy, not audit truth. Controls:
same retained expression/removal of credit (formula-only), next-generation
wipe, wholly random propose, dev-best fixed expression and fixed projections,
equal-norm scalar, equal-effective-rank random, original full step, no-update,
true nuisance direction control (not deployable). All get 2×24 reference
observations per world and matched shadow validation of three candidate rules
per generation per adaptive arm; fixed comparators don't benefit from that
extra scoring. Exact oracle or other diagnostics not counted as deployable.
Per seed 24 generations ×8 worlds (1 support, 7 blind replay) and 8D convex
one-step objectives. Four equally represented phases: aligned separate noise,
distributed true nuisance, distorted references, shared nuisance/useful signal.
Rank/orientation/latent gradients shifted in late audit, not exposed as labels.
Dev seeds 1187–1189; audit 1191–1196. Before opening audit: oracle menu vs
dev-fixed mean loss headroom >=5%. Narrow test: true aligned phase A projection
reduces mean loss >=10% relative to norm-matched scalar and random; wins 5/6.
Meta gate in late 6 generations: 5% lower loss against wipe, formula-only,
random proposal and dev-fixed, 5/6 joint, improvement vs wipe from early
to late >=3 percentage points. Stop after six audited seeds or failed dev gate;
count failed proposals and cost. Not extrapolated to RSI beyond this fixture.
