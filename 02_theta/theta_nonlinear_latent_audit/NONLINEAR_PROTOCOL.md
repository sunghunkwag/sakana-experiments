# Hypothesis fixed before held-out runs
The frozen, actual Theta-200M decoder applied nonlinearly each online step
improves adaptation vs freezing its local weight-space Jacobian. Reuse the same
JEPA2.1 × CfC feature model, 768-weight head, source-trained decoder delta and
8-dimensional source-derived latent chart. Directly optimize the 8 coefficients
in z = z0 + A c via autograd through D every step, not projected weight updates.
Map both exact and linearized arms to the identical anchored starting head.
Normalize coordinates so the initial decoder Jacobian is approximately
orthonormal, giving the same local scale as linearized/replay and dense/replay.
Include stock and previously tuned checkpoints × nonlinear and local-linear
(2×2), and original frozen secant writer, PCA and dense. All use the same one
fresh example and one archived example each step (first available after t=0),
same coefficients (.75/.25), .60 step gain and .004 weight anchor penalty.
No future targets at prediction time. Equal sample/update budget, not equal
FLOPs; report timings. Freeze backbone and Theta parameters online.
Fresh seeds 5311–5322, 24 original steps, 24 hidden changed steps, 24 return.
Primary first 12 changed steps. Passing requires >=5% lower mean error than
both tuned local-linear and dense, wins >=9/12 against each, and at most 2%
worse than dense in the first 12 returning steps. Include curve geometry and
paired uncertainty. Source development only, no tuning to held-out metrics.
No meta-RL, recursive search or full-dimensional latent optimization claim.
